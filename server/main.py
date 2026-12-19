import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel


def load_env_file() -> None:
    """加载 server/.env 文件中的环境变量（不覆盖已存在的系统环境变量）。"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_env_file()


class SimpleCORSMiddleware:
    """轻量 ASGI 跨域中间件，避免 Starlette CORSMiddleware 在 IDE 中触发 ParamSpec 误报。"""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope.get("method") == "OPTIONS":
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"access-control-allow-origin", b"*"),
                        (b"access-control-allow-methods", b"*"),
                        (b"access-control-allow-headers", b"*"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        async def send_with_cors(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"access-control-allow-origin", b"*"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_cors)


fastapi_app = FastAPI(title="Pulse Ledger Agent Server")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY", "YOUR_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
)
MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-chat")
SKILLS_DIR = Path(__file__).parent / "skills"


def load_skill(skill_name: str) -> str:
    """按需读取指定技能目录下的 SKILL.md 规范文档。"""
    skill_file = SKILLS_DIR / skill_name / "SKILL.md"
    if not skill_file.exists():
        return ""
    return skill_file.read_text(encoding="utf-8")


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_expense_on_device",
            "description": "当用户提到任何支出或消费金额时，调用此工具将单条消费记录下发给 Android 客户端写入本地账本；若有多笔消费，请为每一笔分别调用一次。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["餐饮", "交通", "住房", "娱乐", "数码", "其他"],
                        "description": "消费类目",
                    },
                    "amount": {
                        "type": "number",
                        "description": "消费金额（元），必须大于 0",
                    },
                    "note": {
                        "type": "string",
                        "description": "简洁的消费备注，例如：咖啡、机械键盘",
                    },
                    "need_user_confirm": {
                        "type": "boolean",
                        "description": "单笔金额大于 500 元时必须为 true，小于等于 500 元时为 false",
                    },
                },
                "required": ["category", "amount", "note", "need_user_confirm"],
            },
        },
    }
]


class AgentStreamRequest(BaseModel):
    messages: list[dict[str, Any]]
    app_context: str = ""


def format_sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def normalize_expense_args(args: dict[str, Any]) -> dict[str, Any]:
    """统一清洗参数并强制执行单笔 > 500 元二次确认规则。"""
    amount = float(args.get("amount", 0) or 0)
    category = str(args.get("category") or "其他")
    if category not in {"餐饮", "交通", "住房", "娱乐", "数码", "其他"}:
        category = "其他"
    note = str(args.get("note") or "消费记录").strip() or "消费记录"
    need_confirm = bool(args.get("need_user_confirm", False)) or (amount > 500)
    return {
        "category": category,
        "amount": amount,
        "note": note,
        "need_user_confirm": need_confirm,
    }


def try_parse_fallback_actions(content: str) -> list[dict[str, Any]]:
    """若模型未走 tool_calls 而是输出了包含 record_expense_on_device / 消费 JSON 的文本，尝试提取。"""
    if not content:
        return []
    actions: list[dict[str, Any]] = []
    # 提取 ```json ... ``` 或花括号对象
    candidates = re.findall(r"\{[\s\S]*?}", content)
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        payload = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
        if isinstance(payload, dict) and "amount" in payload:
            actions.append(normalize_expense_args(payload))
    return actions


@fastapi_app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME}


@fastapi_app.post("/api/agent/stream")
def agent_stream(req: AgentStreamRequest) -> StreamingResponse:
    skill_content = load_skill("budget-advisor")
    system_prompt = (
        "你是嵌入在 Android 记账 App 中的智能助手。\n"
        "请严格遵守以下技能规范：\n"
        f"{skill_content}\n\n"
        f"当前客户端上下文：{req.app_context or '无'}\n"
        "核心规则：\n"
        "1. 只要用户表达了消费、花钱、购买、记账且包含金额，必须调用 record_expense_on_device 工具，不要只用文字回复。\n"
        "2. 一句话中包含多笔消费时，请为每一笔分别调用 record_expense_on_device。\n"
        "3. 单笔金额大于 500 元时，need_user_confirm 必须设为 true。\n"
        "4. 纯闲聊或预算咨询（不含具体消费记账）时，直接用简洁中文回复。"
    )
    full_messages = [{"role": "system", "content": system_prompt}] + req.messages

    def event_stream():
        try:
            yield format_sse({"type": "status", "text": "正在分析消费意图..."})

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=full_messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.1,
            )
            assistant_msg = response.choices[0].message
            emitted_any = False

            if assistant_msg.tool_calls:
                for idx, tool_call in enumerate(assistant_msg.tool_calls):
                    raw_args = tool_call.function.arguments or "{}"
                    parsed_args = normalize_expense_args(json.loads(raw_args))
                    if parsed_args["amount"] <= 0:
                        continue
                    emitted_any = True
                    yield format_sse(
                        {
                            "type": "client_action",
                            "call_id": tool_call.id or f"call_{idx}",
                            "tool_name": tool_call.function.name,
                            "args": parsed_args,
                        }
                    )

            if not emitted_any and assistant_msg.content:
                fallback_list = try_parse_fallback_actions(assistant_msg.content)
                for idx, item in enumerate(fallback_list):
                    if item["amount"] <= 0:
                        continue
                    emitted_any = True
                    yield format_sse(
                        {
                            "type": "client_action",
                            "call_id": f"fallback_{idx}",
                            "tool_name": "record_expense_on_device",
                            "args": item,
                        }
                    )

            if emitted_any:
                summary_text = assistant_msg.content or "已解析记账指令，请在客户端确认或查看结果。"
                yield format_sse({"type": "message", "text": summary_text})
            else:
                yield format_sse(
                    {
                        "type": "message",
                        "text": assistant_msg.content or "我没有理解你的意思，可以再说一遍吗？",
                    }
                )

            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield format_sse({"type": "error", "text": f"处理失败：{exc}"})
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


app = SimpleCORSMiddleware(fastapi_app)
