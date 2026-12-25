import base64
import json
import mimetypes
import os
import re
from collections import deque
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_openai import ChatOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt
from tqdm import tqdm
from utils.extract_GB_index import extract_GB_from_html

load_dotenv()


# content_list_file = "test/458-478_content_list.json"
# layout_file = "test/458-478_layout.json"


# pdf_file = Path("data/规范pdf_非clean/GB 50151-2010 泡沫灭火系统设计规范.pdf")
# pdf_file = Path("data/规范pdf_非clean/GB 50015-2019 建筑给水排水设计标准.pdf")
# pdf_file = Path("data/规范pdf_非clean/住建部令第58号.pdf")
# pdf_file = Path("data/规范pdf_非clean/建筑内部装修防火施工及验收规范 GB 50354-2005.pdf")
# pdf_file = Path("data/规范pdf_非clean/建筑灭火器配置验收及检查规范 GB 50444-2008.pdf")
# pdf_file = Path("data/规范pdf_非clean/GB 50222-2017 建筑内部装修设计防火规范.pdf")
# pdf_file = Path(
#     "data/规范pdf_非clean/GB 51309-2018消防应急照明和疏散指示系统技术标准.pdf"
# )
# doc = pymupdf.open(pdf_file)


# parserd_dir = Path("data/规范pdf_非clean/parser_outputs/", pdf_file.stem)
# layout_file = Path(parserd_dir, "layout.json")
# content_list_file = [
#     f for f in os.listdir(parserd_dir) if f.endswith("content_list.json")
# ][0]
# content_list_file = Path(parserd_dir, content_list_file)

# doc = pymupdf.open(
#     "data/规范pdf_非clean/GB 50015-2019 建筑给水排水设计标准-458-478.pdf"
#     # "data/规范pdf_非clean/GB 50151-2010 泡沫灭火系统设计规范.pdf"
# )
# page = doc[4]
# # # for page in doc: # iterate the document pages
# # # text = page.get_text() # get plain text encoded as UTF-8


# print(f"页数: {doc.page_count}, 大小: {page.rect.width}x{page.rect.height}")
# page_with = page.rect.width
# page_height = page.rect.height
# bbox = [167,176, 472, 373]

# clip_pix = [
#     int(bbox[0] * page_with / 1000),
#     int(bbox[1] * page_height / 1000),
#     int(bbox[2] * page_with / 1000),
#     int(bbox[3] * page_height / 1000),
# ]
# print(clip_pix)
# # pix = page.get_pixmap(clip=pymupdf.Rect(x0=77,y0=249,x1=344,y1=412),matrix=pymupdf.Matrix(1.5,1.5))  # render page to an image
# pix = page.get_pixmap(
#     clip=pymupdf.Rect(x0=clip_pix[0], y0=clip_pix[1], x1=clip_pix[2], y1=clip_pix[3]),
#     matrix=pymupdf.Matrix(1.5, 1.5),
# )  # render page to an image
# output_name = "test1.png"
# pix.save(output_name)
# print(f"已保存: {output_name}, 分辨率: {pix.width}x{pix.height}")


# with open(content_list_file) as f:
#     content_list = json.load(f)

# # image_blocks = []
# image_blocks = deque()
# cur_page_idx = 0
# for i, block in enumerate(content_list):

#     page_idx = block["page_idx"]
#     if page_idx != cur_page_idx:

#         while len(image_blocks) > 0:
#             cur_image_block = image_blocks.popleft()
#             cur_image_center = (
#                 (cur_image_block["bbox"][0] + cur_image_block["bbox"][2]) / 2,
#                 (cur_image_block["bbox"][1] + cur_image_block["bbox"][3]) / 2,
#             )
#             if len(image_blocks) > 0:
#               next_image_block = image_blocks.popleft()
#               next_image_bbox = next_image_block["bbox"]

#               if (
#                   cur_image_center[1] < next_image_bbox[3]
#                   and cur_image_center[1] > next_image_bbox[1]
#               ):
#                   final_bbox = [
#                       min(cur_image_block["bbox"][0], next_image_bbox[0]),
#                       min(cur_image_block["bbox"][1], next_image_bbox[1]),
#                       max(cur_image_block["bbox"][2], next_image_bbox[2]),
#                       max(cur_image_block["bbox"][3], next_image_bbox[3]),
#                   ]
#               else:
#                   final_bbox = cur_image_block["bbox"]
#                   image_blocks.appendleft(next_image_block)
#             else:
#                 final_bbox = cur_image_block["bbox"]

#             page = doc[cur_page_idx]
#             page_with = page.rect.width
#             page_height = page.rect.height
#             clip_pix = [
#                 int(final_bbox[0] * page_with / 1000),
#                 int(final_bbox[1] * page_height / 1000),
#                 int(final_bbox[2] * page_with / 1000),
#                 int(final_bbox[3] * page_height / 1000),
#             ]

#             output_name = f"test/output_images/page_{cur_page_idx}_golbal_idx_{cur_image_block["global_idx"]}.png"
#             page.get_pixmap(
#                 clip=pymupdf.Rect(
#                     x0=clip_pix[0], y0=clip_pix[1], x1=clip_pix[2], y1=clip_pix[3]
#                 ),
#                 matrix=pymupdf.Matrix(1.5, 1.5),
#             ).save(output_name)
#             print(f"已保存: {output_name}")

#         cur_page_idx = page_idx

#     block_type = block["type"]
#     bbox = block["bbox"]
#     if block_type == "image":
#         block.update({"global_idx": i})
#         image_blocks.append(block)


def predict_header_level(text):
    """
    根据文本内容判断标题级别 (GB标准/论文风格)

    Returns:
        int: 1 (一级标题), 2 (二级标题), 3 (三级标题), 0 (正文/非标题)
    """
    text = text.strip()
    toc_pattern = re.compile(r"^(.*?)[\(（]\s*(\d+)\s*[\)）]\s*$")
    # --- 1. 三级标题判断 (最为具体，优先判断) ---
    # 模式: 数字.数字.数字 (如 "3.1.1", "3.1.1 条文内容")
    # 逻辑:以此开头，后面跟着空格或直接结束
    title_level = (None,)
    match_content = None
    if re.match(r"^\d+\.\d+\.\d+(\s+|$)", text):
        title_level = 3
        match_content = re.match(r"^\d+\.\d+\.\d+(\s+|$)", text)

    # --- 2. 二级标题判断 ---
    # 模式: 数字.数字 (如 "3.1", "3.1 一般规定")
    if re.match(r"^\d+\.\d+(\s+|$)", text):
        title_level = 2
        match_content = re.match(r"^\d+\.\d+(\s+|$)", text)

    # --- 3. 一级标题判断 ---
    # 情况A: 纯数字开头 (如 "3 防烟系统设计", "1 总则")
    if re.match(r"^\d+(\s+|$)", text):
        title_level = 1
        match_content = re.match(r"^\d+(\s+|$)", text)

    # 情况B: 中文数字开头 (如 "第一章", "第一节")
    if re.match(r"^第[一二三四五六七八九十百]+[章篇]", text):
        title_level = 1
        match_content = re.match(r"^第[一二三四五六七八九十百]+[章篇]", text)

    # 情况C: 附录 (如 "附录A", "附录 A")
    if re.match(r"^附录\s*[A-Z]", text):
        title_level = -1
        match_content = re.match(r"^附录\s*[A-Z]", text)
        if toc_pattern.match(text) is not None:
            return -3, None
        return title_level, match_content

    # 目录的内容，误识别为了title
    if title_level in [1, 2, 3]:
        if toc_pattern.match(text) is not None:
            return -3, None
        else:
            return title_level, match_content
    # 情况D: 特殊固定词 (如 "前言", "目次") - 可根据需要扩展
    special_h1 = ["前言", "目录", "目次", "编制说明", "条文说明"]
    if text in special_h1:
        return -2, None

    # --- 4. 默认视为正文 ---
    return 0, None


def get_max_title_level(content_list_file):
    with open(content_list_file, "r", encoding="utf-8") as f:
        content_list = json.load(f)
    # 用来判断是不是目录的内容,去除掉目录的干扰
    toc_pattern = re.compile(r"^(.*?)[\(（]\s*(\d+)\s*[\)）]\s*$")
    max_title_level = 1
    for item in content_list:
        block_type = item[
            "type"
        ]  # text,page_number,  list and sub_type= text,table,image
        if block_type == "text":
            title_level, match_content = predict_header_level(item["text"])
            is_title = title_level > 0
            if is_title:
                max_title_level = max(max_title_level, title_level)

        if block_type == "list" and item["sub_type"] == "text":
            for text in item["list_items"]:
                title_level, match_content = predict_header_level(text)
                is_title = title_level > 0
                if is_title:
                    max_title_level = max(max_title_level, title_level)
    return max_title_level


def get_context_blocks1(pdf_info, page_idx, inter_index):
    context_blocks = deque()
    page = pdf_info[page_idx]
    # 获取前后各5个块作为上下文
    for i in reversed(range(max(0, inter_index - 5), inter_index)):
        context_blocks.appendleft(page["para_blocks"][i])
    if len(context_blocks) < 5 and page_idx > 0:
        # 从前一页补充
        prev_page = pdf_info[page_idx - 1]
        prev_needed = 5 - len(context_blocks)
        for i in reversed(
            range(
                max(0, len(prev_page["para_blocks"]) - prev_needed),
                len(prev_page["para_blocks"]),
            )
        ):
            context_blocks.appendleft(prev_page["para_blocks"][i])

    last_context_block_count = 0
    for i in range(inter_index + 1, min(len(page["para_blocks"]), inter_index + 6)):
        context_blocks.append(page["para_blocks"][i])
        last_context_block_count += 1

    if last_context_block_count < 5 and page_idx < len(pdf_info) - 1:
        # 从后一页补充
        next_page = pdf_info[page_idx + 1]
        next_needed = 5 - last_context_block_count
        for i in range(0, min(next_needed, len(next_page["para_blocks"]))):
            context_blocks.append(next_page["para_blocks"][i])
    return context_blocks


def get_context_blocks(content_list_file, pdf_info, page_idx, inter_index):
    context_blocks = []
    current_page = pdf_info[page_idx]

    # 向前查找标题
    title_level = 0
    title_match = None
    max_title_level = get_max_title_level(content_list_file)
    prev_have_seq_list = False
    # 从当前块向前查找,找到第一个标题

    for i in range(inter_index - 1, -1, -1):
        block = current_page["para_blocks"][i]
        if block["type"] == "text":
            text_content = ""
            for line in block["lines"]:
                for span in line["spans"]:
                    text_content += span["content"]

            level, match = predict_header_level(text_content)
            # 如果最大的标题级别>=2级标题，则这里识别出来的1级标题可能为有序列表，不作为标题处理
            if level == 1 and max_title_level >= 3:
                level = -100

                # if not prev_have_seq_list:
                #     if i - 1 >= 0:
                #         prev_block = current_page["para_blocks"][i - 1]
                #     else:
                #         prev_block = None
                #     if prev_block and prev_block["type"] == "text":
                #         prev_text_content = ""
                #         for line in prev_block["lines"]:
                #             for span in line["spans"]:
                #                 prev_text_content += span["content"]
                #         prev_level, prev_match = predict_header_level(prev_text_content)
                #         # 为有序列表，而不是1级标题
                #         if prev_level == 1:
                #             prev_have_seq_list =True
                #             level = -100
                # else:
                #     level = -100

            if level > 0:  # 找到标题
                title_level = level
                title_match = match
                #
                # for j in range(i-1, -1, -1):

                # 从标题后开始收集内容
                for j in range(i, inter_index):
                    context_blocks.append(current_page["para_blocks"][j])
                break
        if block["type"] == "list" and block["sub_type"] == "text":
            for t in range(len(block["blocks"]) - 1, -1, -1):
                item = block["blocks"][t]
                if item["type"] == "text":
                    text_content = ""
                    for line in item["lines"]:
                        for span in line["spans"]:
                            text_content += span["content"]

                    level, match = predict_header_level(text_content)
                    if level == 1 and max_title_level >= 3:
                        level = -100
                    # if level == 1:
                    #     if not prev_have_seq_list:
                    #         if t - 1 >= 0:
                    #             prev_block = block["blocks"][t - 1]
                    #         else:
                    #             prev_block = None

                    #         # prev_block = block["blocks"][t - 1] if t - 1 >= 0 else None
                    #         if prev_block and prev_block["type"] == "text":
                    #             prev_text_content = ""
                    #             for line in prev_block["lines"]:
                    #                 for span in line["spans"]:
                    #                     prev_text_content += span["content"]
                    #             prev_level, prev_match = predict_header_level(
                    #                 prev_text_content
                    #             )
                    #             # 为有序列表，而不是1级标题
                    #             if prev_level == 1:
                    #                 prev_have_seq_list =True
                    #                 level = -100
                    #     else:
                    #         level = -100
                    if level > 0:  # 找到标题
                        title_level = level
                        title_match = match
                        # 从标题后开始收集内容
                        for t in range(t, len(block["blocks"])):
                            context_blocks.append(block["blocks"][t])

                        for j in range(i + 1, inter_index):
                            context_blocks.append(current_page["para_blocks"][j])
                        break
            if title_level > 0:
                break

    # 如果当前页没找到标题,向前翻页查找
    if title_level == 0 and page_idx > 0:
        for prev_page_idx in range(page_idx - 1, -1, -1):
            prev_page = pdf_info[prev_page_idx]
            for i in range(len(prev_page["para_blocks"]) - 1, -1, -1):
                block = prev_page["para_blocks"][i]
                if block["type"] == "text":
                    text_content = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text_content += span["content"]
                    level, match = predict_header_level(text_content)
                    if level == 1 and max_title_level >= 3:
                        level = -100
                    # if level == 1:
                    #     if not prev_have_seq_list:
                    #             if i - 1 >= 0:
                    #                 prev_block = prev_page["para_blocks"][i - 1]
                    #             else:
                    #                 prev_block = None
                    #             if prev_block and prev_block["type"] == "text":
                    #                 prev_text_content = ""
                    #                 for line in prev_block["lines"]:
                    #                     for span in line["spans"]:
                    #                         prev_text_content += span["content"]
                    #                 prev_level, prev_match = predict_header_level(
                    #                     prev_text_content
                    #                 )
                    #                 # 为有序列表，而不是1级标题
                    #                 if prev_level == 1:
                    #                     prev_have_seq_list =True
                    #                     level = -100
                    #     else:
                    #         level = -100
                    # 找到了
                    if level > 0:
                        title_level = level
                        title_match = match
                        # 从标题后到当前页的内容都加入

                        for j in range(i, len(prev_page["para_blocks"])):
                            context_blocks.append(prev_page["para_blocks"][j])

                        # 加入中间页的内容
                        for mid_page_idx in range(prev_page_idx + 1, page_idx):
                            mid_page = pdf_info[mid_page_idx]
                            for block in mid_page["para_blocks"]:
                                context_blocks.append(block)
                        # 加入当前页从开始到当前块的内容
                        for j in range(0, inter_index):
                            context_blocks.append(current_page["para_blocks"][j])
                        break
                if title_level > 0:
                    break

                if block["type"] == "list" and block["sub_type"] == "text":
                    for t in range(len(block["blocks"]) - 1, -1, -1):
                        item = block["blocks"][t]
                        # for t, item in enumerate(block["blocks"][::-1]):
                        if item["type"] == "text":
                            text_content = ""
                            for line in item["lines"]:
                                for span in line["spans"]:
                                    text_content += span["content"]
                            level, match = predict_header_level(text_content)
                            if level == 1 and max_title_level >= 3:
                                level = -100
                            # if level == 1:
                            #     if not prev_have_seq_list:
                            #         if t - 1 >= 0:
                            #             prev_block = block["blocks"][t - 1]
                            #         else:
                            #             prev_block = None
                            #         # prev_block = (
                            #         #     block["blocks"][t - 1] if t - 1 >= 0 else None
                            #         # )
                            #         if prev_block and prev_block["type"] == "text":
                            #             prev_text_content = ""
                            #             for line in prev_block["lines"]:
                            #                 for span in line["spans"]:
                            #                     prev_text_content += span["content"]
                            #             prev_level, prev_match = predict_header_level(
                            #                 prev_text_content
                            #             )
                            #             # 为有序列表，而不是1级标题
                            #             if prev_level == 1:
                            #                 prev_have_seq_list =True
                            #                 level = -100
                            #     else:
                            #         level = -100
                            # 找到了
                            if level > 0:
                                title_level = level
                                title_match = match
                                # 从标题后到当前页的内容都加入

                                for t in range(t, len(block["blocks"])):
                                    context_blocks.append(block["blocks"][t])
                                # 加入中间页的内容
                                for mid_page_idx in range(prev_page_idx + 1, page_idx):
                                    mid_page = pdf_info[mid_page_idx]
                                    for block in mid_page["para_blocks"]:
                                        context_blocks.append(block)
                                # 加入当前页从开始到当前块的内容
                                for j in range(0, inter_index):
                                    context_blocks.append(
                                        current_page["para_blocks"][j]
                                    )
                                break
                    if title_level > 0:
                        break
            if title_level > 0:
                break

    # 向后收集内容,直到遇到同级或更高级别的标题
    for i in range(inter_index + 1, len(current_page["para_blocks"])):
        block = current_page["para_blocks"][i]
        if block["type"] == "text":
            text_content = ""
            for line in block["lines"]:
                for span in line["spans"]:
                    text_content += span["content"]

            level, match = predict_header_level(text_content)
            if level == 1 and max_title_level >= 3:
                level = -100
            if level > 0 and level <= title_level:  # 遇到同级或更高级标题,停止
                return context_blocks

        if block["type"] == "list" and block["sub_type"] == "text":
            for t, item in enumerate(block["blocks"]):
                if item["type"] == "text":
                    text_content = ""
                    for line in item["lines"]:
                        for span in line["spans"]:
                            text_content += span["content"]

                    level, match = predict_header_level(text_content)
                    if level == 1 and max_title_level >= 3:
                        level = -100
                    if level > 0 and level <= title_level:  # 遇到同级或更高级标题,停止
                        for i in range(0, t):
                            context_blocks.append(block["blocks"][i])
                        return context_blocks
        context_blocks.append(block)

    # 如果当前页后续内容不够,继续向后翻页
    if page_idx < len(pdf_info) - 1:
        for next_page_idx in range(page_idx + 1, len(pdf_info)):
            next_page = pdf_info[next_page_idx]
            for i in range(len(next_page["para_blocks"])):
                block = next_page["para_blocks"][i]
                if block["type"] == "text":
                    text_content = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text_content += span["content"]

                    level, match = predict_header_level(text_content)
                    if level == 1 and max_title_level >= 3:
                        level = -100
                    if level > 0 and level <= title_level:  # 遇到同级或更高级标题,停止
                        return context_blocks

                # TODO：对list类型进行判断
                if block["type"] == "list" and block["sub_type"] == "text":
                    for t, item in enumerate(block["blocks"]):
                        if item["type"] == "text":
                            text_content = ""
                            for line in item["lines"]:
                                for span in line["spans"]:
                                    text_content += span["content"]

                            level, match = predict_header_level(text_content)
                            if level == 1 and max_title_level >= 3:
                                level = -100
                            if (
                                level > 0 and level <= title_level
                            ):  # 遇到同级或更高级标题,停止
                                for i in range(0, t):
                                    context_blocks.append(block["blocks"][i])
                                return context_blocks
                context_blocks.append(block)

    return context_blocks


def get_context_text(context_blocks):
    context_text = ""
    for block in context_blocks:
        block_type = block["type"]
        if block_type == "text":
            for line in block["lines"]:
                for span in line["spans"]:
                    context_text += span["content"] + "\n"
        elif block_type == "list" and block["sub_type"] == "text":
            for item in block["blocks"]:
                if item["type"] == "text":
                    for line in item["lines"]:
                        for span in line["spans"]:
                            context_text += span["content"] + "\n"
    return context_text


def _image_to_data_url(image_path) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if mime is None:
        # 常见兜底，也可按你实际图片类型写死为 image/png 或 image/jpeg
        mime = "image/jpeg"

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


@retry(retry=retry_if_exception_type(OutputParserException), stop=stop_after_attempt(6))
def generate_image_caption(image_path, context_text=None):
    krypto_llm = ChatOpenAI(
        # model="gemini-2.5-pro",
        # model="gemini-2.5-flash",
        # model="gemini-3-flash-preview",
        model="gemini-2.5-pro-preview-05-06-token",
        # model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )
    # llm = ChatOpenAI(
    #     model="【官方高速率-2💰】gemini-2.5-pro",
    #     temperature=0,
    #     base_url=os.environ["OPENAI_BASE_URL"],
    #     api_key=os.environ["OPENAI_API_KEY"],
    # )
    llm = krypto_llm
    image_data_url = _image_to_data_url(image_path)
    human_message_with_context_content = HumanMessagePromptTemplate.from_template(
        [
            {
                "type": "text",
                "text": """假如你是一个消防AI助手，你需要根据所给的图片来理解图片中的内容，并输出图片的相关描述，你可以参考上下文的内容来更好地理解图片内容,你输出的描述内容中不需要包含图号以及图名等信息.同时你需要根据上下文的内容和图片提取出该图片的图的编号以及图的名称
## 输出格式
你需要以json的格式输出对应的结果，输出的结构如下
```json
{
"图片整体描述": "str",
"详细内容分析": "str",
"fig_number": "str", # 例如图1.2.1,不存在则输出空字符串
"fig_name": "str" # 图片的名称,不存在则输出空字符串
}
## 上下文内容
{{context_text}}
""",
            },
            {"type": "image_url", "image_url": {"url": "{{image_data_url}}"}},
        ],
        template_format="mustache",
    )
    human_message_without_context_content = HumanMessagePromptTemplate.from_template(
        [
            {
                "type": "text",
                "text": """假如你是一个消防AI助手，你需要根据所给图片来理解图片中的内容，并输出图片的相关描述
## 输出格式
你需要以json的格式输出图片的整体描述和详细内容分析即可；输出的结构如下
```json
{
"图片整体描述": "str",
"详细内容分析": "str"
}
""",
            },
            {"type": "image_url", "image_url": {"url": "{{image_data_url}}"}},
        ],
        template_format="mustache",
    )
    prompt = ChatPromptTemplate.from_messages([human_message_with_context_content])
    messages = prompt.format_messages(
        context_text=context_text, image_data_url=image_data_url
    )
    parser = JsonOutputParser()
    chain = llm | parser
    res = chain.invoke(messages)
    return res


def generate_image_caption_for_single_dir(data_dir: str):
    image_dir = Path(data_dir, "images")
    image_context_path = Path(data_dir, "image_contexts.json")
    with open(image_context_path, "r", encoding="utf-8") as f:
        image_contexts = json.load(f)

    for image_info in tqdm(image_contexts):
        if "image_summary" in image_info and "image_desc" in image_info:
            continue
        image_path = Path(image_dir, Path(image_info["image_path"]).name)
        context_text = image_info.get("context_text", "")
        res = generate_image_caption(image_path, context_text)
        image_info["image_summary"] = res["图片整体描述"]
        image_info["image_desc"] = res["详细内容分析"]
        image_info["fig_number"] = res.get("fig_number", "")

        if image_info["fig_number"] != "" and not image_info["fig_number"].startswith(
            "图"
        ):
            image_info["fig_number"] = "图" + image_info["fig_number"]
        image_info["fig_name"] = res.get("fig_name", "")
        with open(image_context_path, "w", encoding="utf-8") as f:
            json.dump(image_contexts, f, ensure_ascii=False, indent=4)
    with open(image_context_path, "w", encoding="utf-8") as f:
        json.dump(image_contexts, f, ensure_ascii=False, indent=4)


def generate_image_caption_for_all(data_root_dir: str):
    data_root_dir = Path(data_root_dir)
    GB_single_dir_list = os.listdir(data_root_dir)
    for GB_single_dir in tqdm(GB_single_dir_list):
        cur_GB_dir_path = os.path.join(data_root_dir, GB_single_dir)
        generate_image_caption_for_single_dir(cur_GB_dir_path)


def extract_image_and_context(pdf_file):
    pdf_file = Path(pdf_file)
    data_dir = pdf_file.parent
    parserd_dir = Path(data_dir, "minerU_parser_outputs", pdf_file.stem)
    layout_file = Path(parserd_dir, "layout.json")
    content_list_file = [
        f for f in os.listdir(parserd_dir) if f.endswith("content_list.json")
    ][0]
    content_list_file = Path(parserd_dir, content_list_file)

    # 获取国标编号
    with open(content_list_file) as f:
        content_list = json.load(f)
    start_content = ""
    for item in content_list[:20]:
        if item["type"] == "text":
            start_content += item["text"] + "\n"
        elif item["type"] == "list" and item["sub_type"] == "text":
            for list_item in item["list_items"]:
                start_content += list_item + "\n"
    GB_number = extract_GB_from_html(start_content)

    doc = pymupdf.open(pdf_file)
    with open(layout_file) as f:
        layout_json = json.load(f)
    pdf_info = layout_json["pdf_info"]
    global_idx = 0
    output_json_list = []
    output_root_dir = Path(data_dir, "extract_outputs", pdf_file.stem)
    if not os.path.exists(output_root_dir):
        os.makedirs(output_root_dir)
    output_images_dir = Path(output_root_dir, "images")
    if not output_images_dir.exists():
        os.mkdir(output_images_dir)
    output_json_path = Path(output_root_dir, "image_contexts.json")
    for page in pdf_info:
        image_blocks = deque()
        page_idx = page["page_idx"]
        page_with = page["page_size"][0]
        page_height = page["page_size"][1]
        for i, para_block in enumerate(page["para_blocks"]):
            block_type = para_block["type"]
            bbox = para_block["bbox"]
            para_block.update({"global_idx": global_idx})
            para_block.update({"page_size": page["page_size"]})
            para_block.update({"page_idx": page_idx})
            if block_type == "image":
                max_bbox = para_block["blocks"][0]["bbox"]
                for block in para_block["blocks"]:
                    max_bbox = [
                        min(max_bbox[0], block["bbox"][0]),
                        min(max_bbox[1], block["bbox"][1]),
                        max(max_bbox[2], block["bbox"][2]),
                        max(max_bbox[3], block["bbox"][3]),
                    ]
                para_block["max_bbox"] = max_bbox
                para_block["context_blocks"] = get_context_blocks(
                    content_list_file, pdf_info, page_idx, i
                )

                image_blocks.append(para_block)

            global_idx += 1
        # 合并同一行的图片块
        # 去除掉没有image_caption的无用图片
        all_bbox = []
        while len(image_blocks) > 0:
            cur_image_block = image_blocks.popleft()
            cur_block_have_image_caption, next_block_have_image_caption = False, False
            # 判断当前的image_block是否有image_caption
            for block in cur_image_block["blocks"]:
                if (
                    block["type"] == "image_caption"
                    or block["type"] == "image_footnote"
                ):
                    cur_block_have_image_caption = True
                    break
            final_bbox = list(cur_image_block["max_bbox"])
            has_any_caption = cur_block_have_image_caption

            # 支持同行 2 张及以上（如 a/b/c）复合子图连锁合并
            while len(image_blocks) > 0:
                cur_center_y = (final_bbox[1] + final_bbox[3]) / 2
                next_image_block = image_blocks.popleft()
                next_image_bbox = next_image_block["max_bbox"]
                if next_image_bbox[1] < cur_center_y < next_image_bbox[3]:
                    final_bbox = [
                        min(final_bbox[0], next_image_bbox[0]),
                        min(final_bbox[1], next_image_bbox[1]),
                        max(final_bbox[2], next_image_bbox[2]),
                        max(final_bbox[3], next_image_bbox[3]),
                    ]
                    for block in next_image_block["blocks"]:
                        if (
                            block["type"] == "image_caption"
                            or block["type"] == "image_footnote"
                        ):
                            has_any_caption = True
                            break
                else:
                    image_blocks.appendleft(next_image_block)
                    break

            # 如果合并后的图像块整体均无 image_caption/footnote，则过滤掉无用装饰图
            if not has_any_caption:
                continue
            page = doc[page_idx]
            output_path = Path(
                output_images_dir,
                f"page_{page_idx}_global_idx_{cur_image_block['global_idx']}.png",
            )
            # output_path = f"test/output_images/{layout_file.parent.stem}/page_{page_idx}_global_idx_{cur_image_block['global_idx']}.png"
            # if not os.path.exists(os.path.dirname(output_path)):
            #     os.makedirs(os.path.dirname(output_path))
            pix = page.get_pixmap(
                clip=pymupdf.Rect(
                    x0=final_bbox[0] - 2,
                    y0=final_bbox[1] - 2,
                    x1=final_bbox[2] + 2,
                    y1=final_bbox[3] + 2,
                ),
                matrix=pymupdf.Matrix(1.5, 1.5),
            )
            img_data = pix.tobytes("png")
            base64_str = base64.b64encode(img_data).decode("utf-8")
            pix.save(output_path)

            data_url = _image_to_data_url(output_path)
            print(f"已保存: {output_path}), 分辨率: {pix.width}x{pix.height}")

            context_text = get_context_text(cur_image_block["context_blocks"])
            output_json_list.append(
                {
                    "image_path": str(output_path),
                    "context_text": context_text,
                    "GB_number": GB_number,
                }
            )

            # print(f"图片上下文文本:\n{context_text}")
            # print("-" * 50)
            # image_captions = generate_image_caption(
            #     image_path=output_path,
            #     context_text=context_text,
            #     )
            # print(image_captions)

    with open(
        output_json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(output_json_list, f, ensure_ascii=False, indent=4)


def extract_all(pdf_dir):
    pdf_dir = Path(pdf_dir)
    pdf_files = pdf_dir.glob("*.pdf")
    for pdf_file in tqdm(pdf_files):
        extract_image_and_context(pdf_file)


# if __name__ == "__main__":
#     content_list_file = "data/规范pdf_非clean/parser_outputs/住建部令第58号/30df60ab-86dc-47f7-b656-4763618dad36_content_list.json"
#     max_title_level = get_max_title_level(content_list_file)
#     print(f"最大标题级别: {max_title_level}")

if __name__ == "__main__":
    # pdf_file = Path("data/规范pdf_非clean/GB 50015-2019 建筑给水排水设计标准.pdf")
    # extract_image_and_context(pdf_file)

    # extract_all("data/规范pdf_clean")
    # generate_image_caption_for_single_dir(
    #     "data/规范pdf_clean/extract_outputs/clean-GB50084-2017《自动喷水喷水灭火系统设计规范》"
    # )
    generate_image_caption_for_all("data/规范pdf_clean/extract_outputs")
