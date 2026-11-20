# aicf_ui/agent.py
"""DSN-UI 综合 Agent 引擎：
整合弹性话题记忆（TopicManager + SegmentedContextAssembler）、情绪动力学（EmotionEngine）、
人格特质系统（PersonalitySystemV3）、harness 工具系统（ToolboxManager 两阶段激活）与模型推理。
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from aicf_ui.config import API_MODE_PASSTHROUGH
from aicf_ui.emotion import DSNUIEmotionEngine, EmotionalState
from aicf_ui.tools import DSNUIToolCoordinator
from aicf_ui.topic_manager import DSNUITopicContextManager, DSNUITopicStore
from aicf.harness.agent.loop import AgentLoop, StreamEvent
from aicf.harness.agent.adapters import NativeToolCallAdapter
from aicf.infra.orchestrator.base import content_shape, count_image_parts
from aicf.infra.orchestrator import (
    ChatMessage,
    ChatResponse,
    IChatClient,
    ModelOrchestrator,
    ToolCall,
)
from aicf.harness.personality import PersonalitySystemV3
from aicf.infra.store.sqlite import SqliteStore

from aicf_ui.logging_setup import log_exception

logger = logging.getLogger("DSNUIAgent")


def extract_last_user_turn(
    messages_raw: List[Dict[str, Any]],
) -> tuple[str, Optional[List[Dict[str, Any]]]]:
    """从客户端消息里取出「本轮用户输入」。

    返回 (纯文本, 原始 content parts)。

    parts 只有在 content 本来就是数组（多模态）时才非 None —— 调用方据此
    决定最终那条 user 消息用结构化 parts 还是纯文本。**不能只取 text 字段**：
    那样 image_url 会在进入上下文装配前就被丢掉，表现为"上传了图片但模型
    说没有图片"。
    """
    for m in reversed(messages_raw or []):
        if m.get("role") != "user":
            continue
        c = m.get("content", "")
        if isinstance(c, list):
            from aicf_ui.integration_api import openai_content_to_parts
            normalized = openai_content_to_parts(c)
            if isinstance(normalized, list) and normalized:
                text = " ".join(
                    str(part.get("text", "")) for part in normalized
                    if isinstance(part, dict) and part.get("type") == "text"
                )
                return text, normalized
            return str(normalized), None
        return str(c), None
    return "", None


class OrchestratorChatClientWrapper(IChatClient):
    """将 ModelOrchestrator 包装为标准 IChatClient 接口。"""

    def __init__(
        self,
        orchestrator: ModelOrchestrator,
        model_name: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.orchestrator = orchestrator
        self.model_name = model_name
        self.temperature = temperature
        # 默认最大输出 tokens 设为当前加载模型支持的上下文长度
        self.max_tokens = max_tokens or orchestrator.get_model_ctx_size(model_name)

    def invoke(self, messages: list[ChatMessage], tools: Optional[list[dict]] = None, **kwargs) -> ChatResponse:
        eff_tokens = kwargs.get("max_tokens") or self.max_tokens
        return self.orchestrator.invoke(
            messages,
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=eff_tokens,
            tools=tools,
            **kwargs,
        )

    async def stream(self, messages: list[ChatMessage], tools: Optional[list[dict]] = None, **kwargs) -> AsyncGenerator[Any, None]:
        eff_tokens = kwargs.get("max_tokens") or self.max_tokens
        kwargs["max_tokens"] = eff_tokens
        agen = self.orchestrator.stream(
            messages,
            model_name=self.model_name,
            temperature=self.temperature,
            tools=tools,
            **kwargs,
        )
        async for chunk in agen:
            yield chunk


class SummaryModelChat:
    """把 orchestrator 上的任意模型适配成 PV3 / 摘要所需的 chat 客户端。

    PV3 的 PersonalityJudge 与 DistillationEngine 期望一个具备
    send_message()/invoke() 的对象；这里用「专门配置的摘要模型」实现，
    使得摘要与人格分析可以走独立（通常更便宜/更快）的模型，
    而不占用对话主模型。

    未配置专用模型时 model_name 为 None，available=False，
    调用方据此回退（PV3 -> 启发式；摘要 -> 跳过）。
    """

    def __init__(
        self,
        orchestrator: ModelOrchestrator,
        model_name: Optional[str] = None,
        max_tokens: int = 1500,
    ):
        self.orchestrator = orchestrator
        self.model_name = model_name
        # PV3 的 _send_with_temp 会临时改写这两个属性，保留以便其生效
        self.temperature: Optional[float] = None
        self.max_tokens = max_tokens

    @property
    def available(self) -> bool:
        return bool(self.model_name)

    def send_message(self, prompt: str, **kwargs) -> str:
        """单轮文本调用（PV3 judge / distillation 使用）。"""
        if not self.model_name:
            raise RuntimeError("未配置专用的摘要/分析模型")
        resp = self.orchestrator.invoke(
            [ChatMessage.user(prompt)],
            model_name=self.model_name,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        return resp.content or ""

    def invoke(self, messages, **kwargs) -> ChatResponse:
        if not self.model_name:
            raise RuntimeError("未配置专用的摘要/分析模型")
        return self.orchestrator.invoke(
            messages,
            model_name=self.model_name,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )

    def complete(self, prompt: str, **kwargs) -> str:
        return self.send_message(prompt, **kwargs)


class DSNUIAgentCoordinator:
    """DSN-UI 核心 Agent 调度中枢。"""

    def __init__(
        self,
        orchestrator: ModelOrchestrator,
        workspace_root: Path,
        data_dir: Optional[Path] = None,
        on_topic_converged: Optional[Callable[[str, str], None]] = None,
    ):
        self.orchestrator = orchestrator
        self.workspace_root = workspace_root
        # 数据目录：优先用配置（DSN_UI_DATA_DIR），否则落到用户目录，
        # 绝不写进 site-packages。
        from aicf_ui.config import UIConfig as _UIC

        self.data_dir = data_dir or Path(_UIC.DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = str(self.data_dir / "dsn_ui_memory.db")
        self.sqlite_store = SqliteStore(self.db_path)
        self.topic_store = DSNUITopicStore(store=self.sqlite_store)

        # 1. 话题上下文记忆管理器
        self.topic_mgr = DSNUITopicContextManager(
            store=self.topic_store,
            on_topic_converged=on_topic_converged,
        )

        # 2. 5D 情绪引擎
        self.emotion_engine = DSNUIEmotionEngine()
        saved_emo = self.topic_store.load_emotion()
        if saved_emo:
            self.emotion_engine.state = EmotionalState(**saved_emo)

        # 3. 工具协调器（纯 harness 工具 + 两阶段 toolbox 激活）
        self.tool_coordinator = DSNUIToolCoordinator(workspace_root=self.workspace_root)

        # 4. 人格动力学系统 PEV3
        cards_dir = workspace_root / "apps" / "dsn_ui" / "character_cards"
        cards_dir.mkdir(parents=True, exist_ok=True)
        default_card = str(cards_dir / "blank_companion.yaml")
        self.pv3 = PersonalitySystemV3(
            db=self.sqlite_store.get_connection(),
            personality_model_chat=None,
            cards_dir=cards_dir,
            default_card_path=default_card,
        )
        self.pv3.init_tables()
        self.uid = 1
        self.pv3.ensure_user_bound(self.uid)

        # 上下文充满后的策略（三选一，可由设置页切换）
        #   drop_oldest  直接丢弃本会话最早的上下文
        #   compact_all  把全部内容压缩成一份摘要
        #   topic_merge  走记忆系统的话题合并（旧话题摘要 + 保留近期原文）
        self._context_overflow_strategy: str = self._load_context_strategy()
        # 专用摘要 / 人格V3分析模型（为空表示沿用当前对话模型）
        self._summary_model_name: Optional[str] = self._load_summary_model()
        # 触发阈值：上下文字符数达到 ctx_size * 该比例时触发策略
        self._context_trigger_ratio: float = self._load_context_trigger_ratio()

        # 基础系统设定
        self.base_system_prompt = "你是一个富有共情力、思维敏锐、乐于助人的智能全能伴侣。"

        # AgentLoop 自主循环步数上限（0 = 不限制），可由设置页面调整
        self._max_steps: int = self._load_max_steps()
        # 工具输出弹性截断字符数上限
        self._tool_max_output_chars: int = self._load_tool_max_output_chars()
        self.tool_coordinator.set_max_output_chars(self._tool_max_output_chars)

        # 把已配置的专用摘要/分析模型绑定到 PV3。
        # 历史实现传入 personality_model_chat=None 且从不更新，
        # 导致 analyze_interaction 永久退化为启发式、摘要任务无人可用。
        self._rebind_summary_model()

    # ── AgentLoop 步数设置 ──

    def _settings_file(self) -> Path:
        return self.data_dir / "agent_settings.json"

    def _load_max_steps(self) -> int:
        """从持久化设置读取 AgentLoop 步数上限（默认 0 = 不限制）。

        历史默认值是 5，会让复杂的多步任务在「思考-动作」进行到一半时被
        截断；改为一律默认不限制，需要限制时由用户在设置页显式指定。
        """
        default = 0
        try:
            f = self._settings_file()
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                val = int(raw.get("max_steps", default))
                return val if 0 <= val <= 10000 else default
        except Exception as e:
            logger.debug("读取 agent_settings 失败: %s", e)
        return default

    def get_max_steps(self) -> int:
        return self._max_steps

    # ── 上下文充满策略 / 专用摘要模型 ──

    VALID_CONTEXT_STRATEGIES = ("drop_oldest", "compact_all", "topic_merge")

    def _load_context_strategy(self) -> str:
        """读取上下文充满后的策略，默认 topic_merge（保持历史行为）。"""
        default = "topic_merge"
        try:
            f = self._settings_file()
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                val = str(raw.get("context_overflow_strategy", default))
                return val if val in self.VALID_CONTEXT_STRATEGIES else default
        except Exception as e:
            logger.debug("读取 context_overflow_strategy 失败: %s", e)
        return default

    def get_context_strategy(self) -> str:
        return self._context_overflow_strategy

    def set_context_strategy(self, strategy: str) -> str:
        val = str(strategy)
        if val not in self.VALID_CONTEXT_STRATEGIES:
            raise ValueError(
                f"未知的上下文策略: {val}，可选 {self.VALID_CONTEXT_STRATEGIES}"
            )
        self._context_overflow_strategy = val
        self._save_settings()
        logger.info("上下文充满策略已设置为: %s", val)
        return val

    def _load_context_trigger_ratio(self) -> float:
        """触发阈值比例（相对模型上下文长度），默认 0.75。"""
        default = 0.75
        try:
            f = self._settings_file()
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                val = float(raw.get("context_trigger_ratio", default))
                return val if 0.1 <= val <= 1.0 else default
        except Exception as e:
            logger.debug("读取 context_trigger_ratio 失败: %s", e)
        return default

    def get_context_trigger_ratio(self) -> float:
        return self._context_trigger_ratio

    def set_context_trigger_ratio(self, ratio: float) -> float:
        val = max(0.1, min(1.0, float(ratio)))
        self._context_trigger_ratio = val
        self._save_settings()
        return val

    def _load_summary_model(self) -> Optional[str]:
        """读取专用摘要/分析模型名；空字符串或缺失表示未配置。"""
        try:
            f = self._settings_file()
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                val = raw.get("summary_model", "")
                val = str(val).strip() if val else ""
                return val or None
        except Exception as e:
            logger.debug("读取 summary_model 失败: %s", e)
        return None

    def get_summary_model(self) -> Optional[str]:
        return self._summary_model_name

    def set_summary_model(self, model_name: Optional[str]) -> Optional[str]:
        """设置专用摘要/人格分析模型，并立即重绑定 PV3。

        传空字符串/None 表示取消专用模型，PV3 将回退到启发式、
        摘要任务跳过（与历史行为一致）。
        """
        val = (str(model_name).strip() if model_name else "") or None
        self._summary_model_name = val
        self._save_settings()
        self._rebind_summary_model()
        logger.info("专用摘要/分析模型已设置为: %s", val or "(未配置)")
        return val

    def _rebind_summary_model(self) -> None:
        """把专用模型绑定到 PV3（人格分析）与摘要器。"""
        try:
            chat = SummaryModelChat(self.orchestrator, self._summary_model_name)
            self.pv3.set_personality_model(chat if chat.available else None)
            logger.info(
                "PV3 人格分析模型绑定: %s",
                self._summary_model_name or "(未配置，将使用启发式分类)",
            )
        except Exception as e:  # noqa: BLE001
            log_exception(logger, "绑定 PV3 分析模型失败", e)

    def _resolve_summary_model(self, fallback_model: str) -> str:
        """摘要调用使用的模型：优先专用模型，否则回退当前对话模型。"""
        return self._summary_model_name or fallback_model

    def _load_tool_max_output_chars(self) -> int:
        """从持久化设置读取工具最大输出字符数（默认 6000）。"""
        default = 6000
        try:
            f = self._settings_file()
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                val = int(raw.get("tool_max_output_chars", default))
                return val if 500 <= val <= 200000 else default
        except Exception as e:
            logger.debug("读取 tool_max_output_chars 失败: %s", e)
        return default

    def get_tool_max_output_chars(self) -> int:
        return self._tool_max_output_chars

    def set_tool_max_output_chars(self, chars: int) -> None:
        """更新并持久化工具最大输出字符数，同时更新工具执行环境。"""
        val = max(500, min(200000, int(chars)))
        self._tool_max_output_chars = val
        self.tool_coordinator.set_max_output_chars(val)
        self._save_settings()

    def set_max_steps(self, steps: int) -> None:
        """更新并持久化 AgentLoop 步数上限（0 = 不限制）。"""
        val = max(0, min(10000, int(steps)))
        self._max_steps = val
        self._save_settings()

    def _save_settings(self) -> None:
        try:
            f = self._settings_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "max_steps": self._max_steps,
                "tool_max_output_chars": self._tool_max_output_chars,
                "context_overflow_strategy": self._context_overflow_strategy,
                "context_trigger_ratio": self._context_trigger_ratio,
                "summary_model": self._summary_model_name or "",
            }
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            logger.warning("保存 agent_settings 失败: %s", e)

    # 为 prompt 预留的输出预算比例：max_tokens 至少要给输入留出空间，
    # 否则 input + max_tokens > ctx_size，llama-server 会直接返回 HTTP 500
    # （表现为 SSE 一起手就 "500 Server Error"，没有任何模型输出）。
    _OUTPUT_BUDGET_RATIO = 0.5

    def _resolve_max_tokens(
        self, requested: Optional[int], model_ctx: int
    ) -> int:
        """计算安全的 max_tokens。

        历史实现直接把 max_tokens 设为整个上下文长度，导致任何非空 prompt
        都会让 input+output 超出 ctx_size 而被 llama-server 拒绝（HTTP 500）。
        这里为输入预留至少一半上下文；用户显式指定的值也会被夹到安全上限内。
        """
        if model_ctx and model_ctx > 0:
            safe_cap = max(256, int(model_ctx * self._OUTPUT_BUDGET_RATIO))
        else:
            safe_cap = 4096

        if requested is not None and requested > 0:
            if requested > safe_cap:
                logger.warning(
                    "请求的 max_tokens=%d 超过安全上限 %d（上下文 %d 的一半），已夹取",
                    requested, safe_cap, model_ctx,
                )
                return safe_cap
            return requested
        return safe_cap

    def get_emotion_summary(self) -> str:
        return self.emotion_engine.summary_text()

    def get_emotion_state(self) -> dict:
        return self.emotion_engine.state.to_dict()

    def get_context_stats(self) -> dict:
        """最近一次弹性上下文装配的统计（预算/折叠/截断）。"""
        return self.topic_mgr.get_assembly_stats()

    @staticmethod
    @staticmethod
    def _convert_raw_message(m: Dict[str, Any]) -> Optional[ChatMessage]:
        """把一条 OpenAI 风格消息转成 ChatMessage（保留多模态与工具字段）。"""
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            from aicf_ui.integration_api import openai_content_to_parts
            content = openai_content_to_parts(content)

        if role == "system":
            return ChatMessage.system(content if isinstance(content, str) else str(content))
        if role == "assistant":
            msg = ChatMessage.assistant(
                content if isinstance(content, str) else str(content))
            # 工具调用必须一起带回去：后续的 role=tool 消息靠 tool_call_id
            # 与之对应，缺了它上游模板会直接报错或把结果丢弃。
            raw_calls = m.get("tool_calls")
            if isinstance(raw_calls, list) and raw_calls:
                msg.tool_calls = raw_calls
            if m.get("reasoning_content"):
                msg.reasoning_content = m["reasoning_content"]
            return msg
        if role == "tool":
            return ChatMessage(
                role="tool",
                content=content if isinstance(content, str) else str(content),
                tool_call_id=m.get("tool_call_id"),
            )
        return ChatMessage(role="user", content=content)

    @classmethod
    def _build_conversation_messages(
        cls,
        messages_raw: List[Dict[str, Any]],
        system_prompt: str,
    ) -> List[ChatMessage]:
        """请求方消息 + DSN 合成的 system 提示词，原样保留工具往返。

        用于「DSN 模式 + 客户端声明了 tools」：此时对话历史里会有
            assistant(tool_calls) → tool(tool_call_id, 结果) → …
        这一串必须完整回传，模型才能看到工具执行结果并据此作答。
        历史实现把上下文交给话题记忆装配，而话题记忆只产出一条 system +
        一条 user —— **工具结果被整段丢掉**，模型于是反复调用同一个工具
        （或声称没有拿到结果）。

        注意：DsnUIAgentCoordinator 是 __new__ 构造的（见 _build_passthrough
        的用法），所以这里刻意做成 classmethod 而不是实例方法。
        """
        out: List[ChatMessage] = []
        if system_prompt:
            out.append(ChatMessage.system(system_prompt))
        for m in messages_raw or []:
            if m.get("role") == "system":
                continue
            converted = cls._convert_raw_message(m)
            if converted is not None:
                out.append(converted)
        return out

    @staticmethod
    def _build_passthrough_messages(
        messages_raw: List[Dict[str, Any]],
    ) -> List[ChatMessage]:
        """passthrough 模式：请求方的 messages **原样**变成上下文。

        不追加任何 system 提示词、不注入记忆/情绪/人格、不做任何改写。
        多模态 content parts 保留结构（见 _build_override_messages 的同类处理）。
        调用方给什么就是什么 —— 这是"完全交给请求方"的字面含义。
        """
        out: List[ChatMessage] = []
        for m in messages_raw or []:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                from aicf_ui.integration_api import openai_content_to_parts
                content = openai_content_to_parts(content)

            if role == "system":
                out.append(ChatMessage.system(
                    content if isinstance(content, str) else str(content)))
            elif role == "assistant":
                out.append(ChatMessage.assistant(
                    content if isinstance(content, str) else str(content)))
            elif role == "tool":
                out.append(ChatMessage(
                    role="tool",
                    content=content if isinstance(content, str) else str(content),
                    tool_call_id=m.get("tool_call_id"),
                ))
            else:
                # 多模态直接构造以保留 parts
                out.append(ChatMessage(role="user", content=content))
        return out

    def _build_override_messages(messages_raw: List[Dict[str, Any]], system_prompt: str) -> List[ChatMessage]:
        """自定义系统提示词模式：直接使用客户端消息，替换其 system 段。"""
        out: List[ChatMessage] = [ChatMessage.system(system_prompt)]
        for m in messages_raw:
            role = m.get("role", "user")
            if role == "system":
                continue
            content = m.get("content", "")
            if isinstance(content, list):
                # 保留多模态结构（image_url 等），不能拍平 —— 否则图像丢失。
                from aicf_ui.integration_api import openai_content_to_parts
                content = openai_content_to_parts(content)
            if role == "user":
                # 纯文本走 ChatMessage.user；多模态直接构造以保留 parts
                if isinstance(content, str):
                    out.append(ChatMessage.user(content))
                else:
                    out.append(ChatMessage(role="user", content=content))
            elif role == "assistant":
                out.append(ChatMessage.assistant(
                    content if isinstance(content, str) else str(content)))
        return out

    #: 缓存前一次 system 提示词，键含（执行模式 / 是否有工具 / 工具 schema）。
    #:
    #: 这是让前缀缓存真正命中的关键：llama-server 的 KV 前缀缓存要求**从头
    #: 开始逐 token 一致**。而 DSN 的 system 提示词里含 PEV3 人格与情绪状态
    #: （每轮都会变），只要它变了，后面全部失效 —— 实测 cache_n 恒为 0，
    #: 前端显示"缓存命中 0%"，即使对话内容完全相同。
    #:
    #: 对策：同一（模式, 工具集）下沿用同一条提示词，让会话前缀在轮次之间
    #: 保持一致。人格/情绪的逐轮变化仍会经 _post_turn 影响记忆与状态，
    #: 只是不再每轮重写 system 头部。
    _system_prompt_cache: Dict[Any, str] = {}

    @staticmethod
    def _tools_signature(tools: Optional[List[Dict[str, Any]]]) -> str:
        """工具集的稳定指纹（顺序无关，避免同样工具因排序不同而重建缓存）。"""
        if not tools:
            return ""
        names = sorted(
            str(t.get("name") or "")
            for t in tools if isinstance(t, dict)
        )
        return "::".join(n for n in names if n)

    def assemble_system_prompt(
        self,
        execution_mode: bool = False,
        client_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        key = (bool(execution_mode), self._tools_signature(client_tools))
        cached = self._system_prompt_cache.get(key)
        if cached is not None:
            return cached

        built = self._build_system_prompt(execution_mode=execution_mode, client_tools=client_tools)
        self._system_prompt_cache[key] = built
        logger.debug(
            "system 提示词已缓存: execution_mode=%s tools=%s chars=%d",
            execution_mode, key[1] or "无", len(built),
        )
        return built

    def _build_system_prompt(
        self,
        execution_mode: bool = False,
        client_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        prompts = [self.base_system_prompt]

        # 1. PEV3 动态人格 Prompt
        try:
            p_prompt = self.pv3.generate_personality_prompt(self.uid)
            if p_prompt:
                prompts.append(p_prompt)
        except Exception as e:
            logger.debug("PEV3 prompt generation skipped: %s", e)

        # 2. 情绪感知 Prompt
        emo_prompt = self.emotion_engine.perception_prompt()
        if emo_prompt:
            prompts.append(emo_prompt)

        # 3. 工具 / 执行模式 Prompt
        # 工具 schema 由 toolbox 两阶段下发，这里只负责说明「如何用」：
        # 先激活（toolbox 索引）再调用，避免一次性注入全部 schema。
        if execution_mode:
            prompts.append(
                "【执行模式已开启】你已接入 harness 工具箱（toolbox）。"
                "可用工具不会一次性全部下发：请先调用 toolbox 工具激活本次任务需要的工具 id，"
                "再调用这些工具。当用户提出具体任务、查找、计算或操作需求时，"
                "请主动激活并调用合适的工具，并基于工具输出给出精准回答。"
            )
        elif client_tools:
            # 客户端函数调用：说明"谁执行"这件事，并固定工具清单文本。
            #
            # 工具 schema 本身是作为顶层 tools 参数下发的，但很多模板会把它
            # 渲染进系统区；只要 schema 顺序变了前缀缓存就失效。这里按名字
            # 排序列出，保证同一工具集每轮产生逐字节相同的提示词。
            names = sorted(
                str(t.get("name")) for t in client_tools
                if isinstance(t, dict) and t.get("name")
            )
            prompts.append(
                "【函数调用模式】本次请求由调用方提供了可调用的函数。"
                "需要外部数据或执行操作时，请直接发起函数调用；"
                "函数的结果会以 tool 消息返回给你，请基于返回内容继续作答，"
                "不要臆测结果，也不要在拿到结果前重复调用同一个函数。"
                f"\n可用函数（按名称排序）：{', '.join(names)}"
            )
        else:
            prompts.append("【执行模式已关闭】当前处于纯对话模式。")

        return "\n\n".join(prompts)

    def _post_turn(self, user_text: str, reply_text: str) -> None:
        """交互后置：记录轮次、演化特质与持久化情绪。"""
        logger.debug(
            "_post_turn 开始: user_chars=%d reply_chars=%d",
            len(user_text or ""), len(reply_text or ""),
        )
        # 1. 话题记忆保存
        try:
            self.topic_mgr.record_turn(user_text, reply_text)
        except Exception as e:  # noqa: BLE001
            # 话题记忆写入失败不应影响主回复，但必须留下完整栈。
            log_exception(logger, "_post_turn: record_turn 失败", e)

        # 2. PEV3 动力学分析
        try:
            cur_topic = self.topic_mgr.get_or_create_current_topic()
            hist_text = ""
            if cur_topic and cur_topic.messages:
                hist_text = "\n".join(f"{m.role}: {m.content}" for m in cur_topic.messages[-6:])
            res = self.pv3.analyze_interaction(
                uid=self.uid,
                user_message=user_text,
                ai_reply=reply_text,
                conversation_history=hist_text,
            )
            if res and res.new_mood:
                m = res.new_mood
                self.emotion_engine.state.joy = float(m.get("joy", self.emotion_engine.state.joy))
                self.emotion_engine.state.sorrow = float(m.get("sadness", self.emotion_engine.state.sorrow))
                self.emotion_engine.state.anger = float(m.get("anger", self.emotion_engine.state.anger))
                self.emotion_engine.state.fear = float(m.get("fear", self.emotion_engine.state.fear))
        except Exception as e:
            logger.debug("PEV3 post-turn analysis error: %s", e)

        # 3. 持久化情绪
        st = self.emotion_engine.state
        self.topic_store.save_emotion(st.joy, st.sorrow, st.anger, st.fear, st.meta)

    # ── 上下文充满策略 ──

    def _context_char_budget(self, model_ctx: int) -> int:
        """本次请求触发策略的字符阈值。

        以模型上下文长度为基准，按用户配置的比例换算成字符数
        （约 1 token ≈ 2 字符的经验值，保守留出输出空间）。
        """
        ratio = self._context_trigger_ratio
        return max(1000, int(model_ctx * 2.0 * ratio))

    def _apply_context_strategy(
        self,
        model_name: str,
        model_ctx: int,
        user_msg: str,
    ) -> bool:
        """按配置的策略处理"上下文充满"。

        返回 True 表示已对历史做了压缩/裁剪，调用方需要重新装配上下文。
        """
        strategy = self._context_overflow_strategy
        limit = self._context_char_budget(model_ctx)

        try:
            if strategy == "drop_oldest":
                changed = self.topic_mgr.drop_oldest_if_needed(limit)
            elif strategy == "compact_all":
                changed = self.topic_mgr.compact_all_if_needed(
                    limit, self._make_summarizer(model_name)
                )
            else:  # topic_merge
                changed = self.topic_mgr.compact_topic_if_needed(
                    limit, self._make_summarizer(model_name)
                )
        except Exception as e:  # noqa: BLE001 - 策略失败不能拖垮整轮对话
            log_exception(logger, f"上下文策略 {strategy} 执行失败", e)
            return False

        if changed:
            logger.info("上下文策略 %s 已生效（阈值 %d 字符）", strategy, limit)
        else:
            logger.debug("上下文策略 %s 未触发（阈值 %d 字符）", strategy, limit)
        return changed

    def _make_summarizer(self, model_name: str) -> Callable[[str], str]:
        """构造摘要函数：优先使用专用摘要模型，否则回退当前对话模型。"""
        target_model = self._resolve_summary_model(model_name)

        def _summarize(hist_text: str) -> str:
            try:
                summary_prompt = [
                    ChatMessage.system(
                        "你是一个专业的会话总结助手。请简明扼要地总结以下前序历史对话"
                        "与工具执行进展，保留核心结论、事实与当前任务状态，"
                        "用于压缩上下文释放空间："
                    ),
                    ChatMessage.user(hist_text),
                ]
                resp = self.orchestrator.invoke(
                    summary_prompt, model_name=target_model, max_tokens=1500
                )
                logger.info(
                    "摘要完成: model=%s input_chars=%d output_chars=%d",
                    target_model, len(hist_text), len(resp.content or ""),
                )
                return resp.content or ""
            except Exception as ex:  # noqa: BLE001
                log_exception(
                    logger, f"摘要调用失败(model={target_model})，本次跳过压缩", ex
                )
                return ""

        return _summarize

    async def chat_stream(
        self,
        messages_raw: List[Dict[str, Any]],
        model_name: str,
        temperature: Optional[float] = None,
        execution_mode: bool = False,
        system_prompt_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        max_steps: Optional[int] = None,
        api_mode: str = "dsn",
        client_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """通过 Agent 循环流式生成回复，支持记忆组装、情绪演化与工具调用。

        client_tools: 请求方在 body.tools 里声明的函数（已归一化为 harness 的
        function 结构）。**仅在非 execution_mode 下生效**，此时走标准 OpenAI
        函数调用语义：把工具声明给模型，模型产生的 tool_calls 原样透传给调用方
        由其自行执行，服务端不执行任何工具。
        历史实现完全忽略 body.tools，API 客户端声明的工具模型根本看不到。

        system_prompt_override 非 None 时，用该文本替代 harness 动态组装的
        提示词生态（话题记忆/情绪/工具箱指令不再注入），即用户自定义超驰。

        api_mode:
          * "dsn"（默认）—— 完整 DSN-exp 能力；
          * "passthrough" —— 完全交给请求方：不注入任何提示词，不跑情绪
            系统，不读写记忆与人格。请求里的 messages 原样送进模型。
        """
        # 上下文与提示词准备：与 chat_invoke 共用同一份逻辑
        # （去重说明见 _prepare_turn_context 的注释）
        user_msg, context_msgs, eff_max_tokens, system_prompt, passthrough = self._prepare_turn_context(
            messages_raw,
            model_name=model_name,
            execution_mode=execution_mode,
            system_prompt_override=system_prompt_override,
            max_tokens=max_tokens,
            api_mode=api_mode,
            client_tools=client_tools,
        )

        client = OrchestratorChatClientWrapper(
            self.orchestrator,
            model_name=model_name,
            temperature=temperature,
            max_tokens=eff_max_tokens,
        )

        # 弹性上下文统计先于首轮推理产出，供前端用量环立即展示预算结构。
        # passthrough 模式没有 DSN 上下文预算，不发这个事件。
        if not passthrough:
            yield {"type": "context_stats", "stats": self.topic_mgr.get_assembly_stats()}

        full_reply_parts = []
        turn_posted = False
        # 标准 OpenAI 函数调用：服务端只声明、不执行，tool_calls 交给调用方。
        use_client_tools = bool(client_tools) and not execution_mode
        if use_client_tools:
            logger.info(
                "客户端函数调用模式: 声明 %d 个工具（服务端不执行）: %s",
                len(client_tools or []),
                [t.get("name") for t in (client_tools or [])][:10],
            )

        try:
            if execution_mode:
                # 启用技能工具体系与 AgentLoop（优先使用单次请求指定的 max_steps，否则使用全局持久化设置）
                effective_steps = self._max_steps if (max_steps is None or max_steps < 0) else max_steps
                loop = AgentLoop(
                    client=client,
                    tools=self.tool_coordinator.tool_reg,
                    toolbox=self.tool_coordinator.toolbox,
                    max_steps=effective_steps,
                    max_output_chars=self._tool_max_output_chars,
                )

                async for ev in loop.run_stream(context_msgs):
                    if ev.kind == "round_start":
                        # 轮次边界：前端据此为每一轮开启独立的 assistant 消息，
                        # 从而正确呈现「思考-动作-思考-动作-最终回答」的分行顺序。
                        yield {"type": "round_start", "round": ev.round}
                    elif ev.kind == "delta" and ev.content:
                        full_reply_parts.append(ev.content)
                        yield {"type": "delta", "content": ev.content}
                    elif ev.kind == "reasoning" and ev.content:
                        yield {"type": "reasoning", "content": ev.content}
                    elif ev.kind == "tool_call" and ev.tool_call:
                        yield {"type": "tool_call", "tool_call": ev.tool_call}
                    elif ev.kind == "tool_result" and ev.tool_result:
                        yield {"type": "tool_result", "tool_result": ev.tool_result}
                    elif ev.kind in ("timings", "usage") and ev.timings:
                        yield {"type": ev.kind, "timings": ev.timings}
                    elif ev.kind == "reply" and ev.reply and not full_reply_parts:
                        full_reply_parts.append(ev.reply)
                        yield {"type": "delta", "content": ev.reply}
                    elif ev.kind == "done":
                        # 终态信号：hit_max 表示模型在步数耗尽后由收束轮给出答复。
                        # 必须透传，否则前端无法区分「正常完成」与「被步数截断」。
                        yield {
                            "type": "done",
                            "hit_max": bool(ev.hit_max),
                            "round": ev.round,
                        }

                full_reply = "".join(full_reply_parts)
                if not passthrough:
                    self._post_turn(user_msg, full_reply)
                turn_posted = True
            else:
                # 纯对话模式（由话题记忆装配上下文后流式推理）
                #
                # 请求方声明了工具时把 schema 一并下发 —— 这是标准 OpenAI
                # 函数调用的关键一步；缺了它模型永远看不到任何工具。
                agen = self.orchestrator.stream(
                    context_msgs,
                    model_name=model_name,
                    temperature=temperature,
                    max_tokens=eff_max_tokens,
                    tools=client_tools if use_client_tools else None,
                )
                saw_tool_calls = False
                async for chunk in agen:
                    if isinstance(chunk, str):
                        full_reply_parts.append(chunk)
                        yield {"type": "delta", "content": chunk}
                    elif isinstance(chunk, dict):
                        r_delta = chunk.get("reasoning_content") or chunk.get("reasoning")
                        if r_delta:
                            yield {"type": "reasoning", "content": r_delta}
                        if chunk.get("tool_calls"):
                            saw_tool_calls = True
                            yield {"type": "tool_calls", "tool_calls": chunk["tool_calls"]}
                        if chunk.get("timings"):
                            yield {"type": "timings", "timings": chunk["timings"]}
                        if chunk.get("usage"):
                            yield {"type": "usage", "usage": chunk["usage"]}

                # 关键：纯对话模式同样必须发出终态信号。
                # 上层 server 依赖 done 生成标准 OpenAI 终态块
                # （choices[0].finish_reason），缺失会导致严格客户端报
                # "Stream ended without finish_reason"。
                # 历史实现只在 execution_mode 分支转发 done，纯对话分支
                # 直接静默结束 —— 这正是该报错的根因。
                #
                # finish_reason 按标准语义给出：模型返回了工具调用时必须报
                # "tool_calls"，否则客户端（OpenAI SDK / LangChain / Cline…）
                # 会当成普通回复，永远不去执行工具。
                yield {
                    "type": "done",
                    "hit_max": False,
                    "round": 1,
                    "finish_reason": "tool_calls" if saw_tool_calls else "stop",
                }

                full_reply = "".join(full_reply_parts)
                if not passthrough:
                    self._post_turn(user_msg, full_reply)
                turn_posted = True
        finally:
            # 关键保障：即使中途报错（如 Response ended prematurely）或用户手动终止，
            # 只要产生了部分回复或执行进展，立即记入话题记忆，确保用户发送「继续」时具有连续上下文！
            if not passthrough and not turn_posted and (full_reply_parts or user_msg):
                partial_reply = "".join(full_reply_parts) or "…[生成中断]"
                try:
                    self._post_turn(user_msg, partial_reply)
                except Exception as ex:
                    log_exception(logger, "中断轮次记忆补偿记录失败", ex)
            logger.debug(
                "chat_stream 退出: turn_posted=%s reply_chars=%d",
                turn_posted, sum(len(p) for p in full_reply_parts),
            )

    def _prepare_turn_context(
        self,
        messages_raw: List[Dict[str, Any]],
        *,
        model_name: str,
        execution_mode: bool,
        system_prompt_override: Optional[str],
        max_tokens: Optional[int],
        api_mode: str,
        client_tools: Optional[List[Dict[str, Any]]],
    ):
        """本轮对话的公共前置：情绪刺激 → 提示词合成 → 上下文装配 → 溢出自愈。

        去重说明（2026-10）：这段逻辑此前在 chat_stream 与 chat_invoke 里各写一份，
        且已经分叉 —— chat_invoke 缺少多模态 parts 处理、上下文溢出自愈
        （_apply_context_strategy）与装配异常日志，导致「流式能保住上下文、
        非流式不能」这类难查的差异。现统一到本方法，两条路径行为一致。

        返回 (user_msg, context_msgs, eff_max_tokens, system_prompt, passthrough)。
        """
        passthrough = api_mode == API_MODE_PASSTHROUGH
        user_msg, user_parts = extract_last_user_turn(messages_raw)

        # 1) 情绪启发式刺激（passthrough 模式下完全不跑情绪系统）
        if user_msg and not passthrough:
            self.emotion_engine.evaluate_text_stimulus(user_msg)

        # 2) 系统提示词合成：passthrough 不注入；超驰用请求方文本；否则动态组装
        if passthrough:
            system_prompt = ""
            context_msgs = self._build_passthrough_messages(messages_raw)
            logger.info(
                "passthrough 模式: 不注入提示词/不跑情绪与记忆，messages=%d",
                len(context_msgs),
            )
        elif system_prompt_override is not None:
            system_prompt = system_prompt_override
            context_msgs = self._build_override_messages(messages_raw, system_prompt)
        else:
            system_prompt = self.assemble_system_prompt(
                execution_mode=execution_mode, client_tools=client_tools,
            )

        # 请求方声明了工具时必须保留完整对话结构：
        # 话题记忆装配只产出「一条 system + 一条 user」，工具往返
        # （assistant.tool_calls → role=tool）会被整段丢弃。
        preserve_conversation = bool(client_tools) and not passthrough
        if preserve_conversation:
            context_msgs = self._build_conversation_messages(messages_raw, system_prompt)
            logger.info(
                "工具会话模式: 保留完整对话结构，messages=%d（其中 tool=%d）",
                len(context_msgs),
                sum(1 for m in context_msgs if m.role == "tool"),
            )

        if system_prompt_override is None and not passthrough and not preserve_conversation:
            # 3) 话题记忆弹性剪裁组装
            logger.debug(
                "上下文装配开始: topics=%d memos=%d current=%s",
                len(self.topic_mgr.topics), len(self.topic_mgr.memos),
                self.topic_mgr.current_topic_id,
            )
            try:
                context_msgs = self.topic_mgr.assemble_context_messages(
                    new_user_message=user_msg or "你好",
                    system_prefix=system_prompt,
                    new_user_parts=user_parts,
                )
            except Exception as e:  # noqa: BLE001
                log_exception(
                    logger,
                    "上下文装配失败(topic_mgr.assemble_context_messages)",
                    e,
                )
                raise
            logger.debug("上下文装配完成: messages=%d", len(context_msgs))
            if user_parts is not None or count_image_parts(context_msgs):
                logger.info(
                    "多模态上下文: 消息=%d 图片=%d 形状=%s",
                    len(context_msgs),
                    count_image_parts(context_msgs),
                    [f"{m.role}:{content_shape(m.content)}" for m in context_msgs],
                )

        model_ctx = self.orchestrator.get_model_ctx_size(model_name)
        eff_max_tokens = self._resolve_max_tokens(max_tokens, model_ctx)

        # 4) 上下文溢出智能自愈；策略生效后需重新装配才会真正生效
        if system_prompt_override is None and not passthrough and not preserve_conversation:
            if self._apply_context_strategy(
                model_name=model_name, model_ctx=model_ctx, user_msg=user_msg,
            ):
                try:
                    context_msgs = self.topic_mgr.assemble_context_messages(
                        new_user_message=user_msg or "你好",
                        system_prefix=system_prompt,
                        new_user_parts=user_parts,
                    )
                except Exception as e:  # noqa: BLE001
                    log_exception(logger, "上下文策略生效后重新装配失败", e)

        return user_msg, context_msgs, eff_max_tokens, system_prompt, passthrough

    def chat_invoke(
        self,
        messages_raw: List[Dict[str, Any]],
        model_name: str,
        temperature: Optional[float] = None,
        execution_mode: bool = False,
        system_prompt_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        max_steps: Optional[int] = None,
        api_mode: str = "dsn",
        client_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ChatResponse:
        """非流式调用入口。

        api_mode 语义与 chat_stream 一致：passthrough 时不注入提示词、
        不跑情绪与记忆，请求方的 messages 原样送进模型。

        client_tools 语义与 chat_stream 一致：非 execution_mode 时把请求方
        声明的工具下发（标准 OpenAI 函数调用，服务端不执行）。
        """
        passthrough = api_mode == API_MODE_PASSTHROUGH
        # 与 chat_stream 共用同一份前置逻辑（去重说明见 _prepare_turn_context）
        user_msg, context_msgs, eff_max_tokens, _system_prompt, passthrough = self._prepare_turn_context(
            messages_raw,
            model_name=model_name,
            execution_mode=execution_mode,
            system_prompt_override=system_prompt_override,
            max_tokens=max_tokens,
            api_mode=api_mode,
            client_tools=client_tools,
        )
        client = OrchestratorChatClientWrapper(
            self.orchestrator,
            model_name=model_name,
            temperature=temperature,
            max_tokens=eff_max_tokens,
        )

        if execution_mode:
            effective_steps = self._max_steps if (max_steps is None or max_steps < 0) else max_steps
            loop = AgentLoop(
                client=client,
                tools=self.tool_coordinator.tool_reg,
                toolbox=self.tool_coordinator.toolbox,
                max_steps=effective_steps,
            )
            res = loop.run(context_msgs)
            if not passthrough:
                self._post_turn(user_msg, res.reply)
            return ChatResponse(content=res.reply)
        else:
            resp = self.orchestrator.invoke(
                context_msgs,
                model_name=model_name,
                temperature=temperature,
                max_tokens=eff_max_tokens,
                tools=client_tools if (client_tools and not execution_mode) else None,
            )
            if not passthrough:
                self._post_turn(user_msg, resp.content)
            return resp
