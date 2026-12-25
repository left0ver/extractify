from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
import os
import base64
import mimetypes
from dotenv import load_dotenv

load_dotenv()


def _image_to_data_url(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if mime is None:
        # 常见兜底，也可按你实际图片类型写死为 image/png 或 image/jpeg
        mime = "image/jpeg"

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


def generate_image_caption(image_path, context_text=None):
    llm = ChatOpenAI(
        model="【官方高速率-2💰】gemini-2.5-pro",
        temperature=0,
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
    )
    image_data_url = _image_to_data_url(image_path)
    human_message = HumanMessagePromptTemplate.from_template(
        [
            {
                "type": "text",
                "text": """假如你是一个消防AI助手，你需要根据所给的上下文文本以及图片来理解图片中的内容，并输出图片的相关描述
## 输出格式
你需要以json的格式输出图片的整体描述和详细内容分析即可；输出的结构如下
```json
{
"图片整体描述": "str",
"详细内容分析": "str"
}
## 上下文内容
{{context_text}}
""",
            },
            {"type": "image_url", "image_url": {"url": "{{image_data_url}}"}},
        ],
        template_format="mustache",
    )
    prompt = ChatPromptTemplate.from_messages([human_message])
    messages = prompt.format_messages(
        context_text=context_text, image_data_url=image_data_url
    )
    res = llm.invoke(messages)

    return res.content


if __name__ == "__main__":
    caption = generate_image_caption(
        image_path="test/output_images/page_0_global_idx_1.png",
        context_text="请用中文生成一段图片描述",
    )
    print(caption)
