import tqdm
import re
import os
import json
from pathlib import Path
from unstructured.partition.docx import partition_docx
from collections import deque


def predict_header_level(text):
    """
    根据文本内容判断标题级别 (GB标准/论文风格)

    Returns:
        int: 1 (一级标题), 2 (二级标题), 3 (三级标题), 0 (正文/非标题)
    """
    text = text.strip()

    # --- 1. 三级标题判断 (最为具体，优先判断) ---
    # 模式: 数字.数字.数字 (如 "3.1.1", "3.1.1 条文内容")
    # 逻辑:以此开头，后面跟着空格或直接结束
    if re.match(r"^\d+\.\d+\.\d+(\s+|$)", text):
        return 3, re.match(r"^\d+\.\d+\.\d+(\s+|$)", text)

    # --- 2. 二级标题判断 ---
    # 模式: 数字.数字 (如 "3.1", "3.1 一般规定")
    if re.match(r"^\d+\.\d+(\s+|$)", text):
        return 2, re.match(r"^\d+\.\d+(\s+|$)", text)

    # --- 3. 一级标题判断 ---
    # 情况A: 纯数字开头 (如 "3 防烟系统设计", "1 总则")
    if re.match(r"^\d+(\s+|$)", text):
        return 1, re.match(r"^\d+(\s+|$)", text)

    # 情况B: 中文数字开头 (如 "第一章", "第一节")
    if re.match(r"^第[一二三四五六七八九十百]+[章篇]", text):
        return 1, re.match(r"^第[一二三四五六七八九十百]+[章篇]", text)

    # 情况C: 附录 (如 "附录A", "附录 A")
    if re.match(r"^附录\s*[A-Z]", text):
        return -1, re.match(r"^附录\s*[A-Z]", text)

    # 情况D: 特殊固定词 (如 "前言", "目次") - 可根据需要扩展
    special_h1 = ["前言", "目录", "目次", "编制说明", "条文说明"]
    if text in special_h1:
        return -2, None

    # --- 4. 默认视为正文 ---
    return 0, None


def parse_content_list(content_list_file):
    with open(content_list_file, "r", encoding="utf-8") as f:
        content_list = json.load(f)
    # image_blocks = deque()
    # last_page_idx = 0
    # for block in content_list:
    #     block_type = block["type"]
    #     cur_page_idx = block["page_idx"]
    #     bbox = block["bbox"]
    #     if block_type == "image":
    #         image_blocks.append(block)

    #     while len(image_blocks) > 0 and cur_page_idx > last_page_idx:
    #         img_block = image_blocks.popleft()
    #         cur_image_center = (
    #             (img_block["bbox"][0] + img_block["bbox"][2]) / 2,
    #             (img_block["bbox"][1] + img_block["bbox"][3]) / 2,
    #         )
            # if len(image_blocks) > 0:
            #     next_img_block = image_blocks.popleft()
            #     next_img_bbox = next_img_block["bbox"]
            #     if (
            #         cur_image_center[1] < next_img_bbox[3]
            #         and cur_image_center[1] > next_img_bbox[1]
            #     ):
            #         # 合并两个img
                    # 

        # last_page_idx = cur_page_idx

    h1_content = ""
    h2_content = ""
    h3_content = ""
    cur_title_level = None
    cur_h1_index = 0
    cur_h2_index = 0
    cur_h3_index = 0
    for item in content_list:
        block_type = item[
            "type"
        ]  # text,page_number,  list and sub_type= text,table,image
        # "text_level": 1, 表示这个是一个title

        # 用来判断是不是目录的内容
        toc_pattern = re.compile(r"^(.*?)[\(（]\s*(\d+)\s*[\)）]\s*")
        if block_type == "text":
            title_level, match_content = predict_header_level(item["text"])
            is_title = title_level != 0 and toc_pattern.match(item["text"]) is None
            if match_content is not None:
                print(match_content.group(0).strip())

            # if title_level in [-1,1,2,3]:

            # 正文
            # if title_level ==0:

            if is_title:
                print(f"预测标题级别: {item['text']} => {title_level}")
            if is_title:
                cur_title_level = title_level
                if title_level == 1:
                    h1_content += item["text"] + "\n"
                elif title_level == 2:
                    h1_content += item["text"] + "\n"
                    h2_content += item["text"] + "\n"
                elif title_level == 3:
                    h1_content += item["text"] + "\n"
                    h2_content += item["text"] + "\n"
                    h3_content += item["text"] + "\n"

        if block_type == "list" and item["sub_type"] == "text":
            for text in item["list_items"]:
                title_level = predict_header_level(text)
                is_title = title_level != 0 and toc_pattern.match(text) is None
                if is_title:
                    print(f"预测标题级别: {item['text']} => {title_level}")
                if is_title:
                    cur_title_level = title_level
                    if title_level == 1:
                        h1_content += item["text"] + "\n"
                    elif title_level == 2:
                        h1_content += item["text"] + "\n"
                        h2_content += item["text"] + "\n"
                    elif title_level == 3:
                        h1_content += item["text"] + "\n"
                        h2_content += item["text"] + "\n"
                        h3_content += item["text"] + "\n"


if __name__ == "__main__":
    content_list_file = "data/规范pdf_非clean/parser_outputs/GBT 51410-2020 建筑防火封堵应用技术标准/edc4a749-0e9a-4a76-957f-09ba85f2d309_content_list.json"
    # content_list_file = "data/规范pdf_非clean/parser_outputs/住建部令第58号/30df60ab-86dc-47f7-b656-4763618dad36_content_list.json"
    parse_content_list(content_list_file)

    # docx_file =""
    # elements = partition_docx(filename="data/规范pdf_非clean/parser_outputs/GBT 51410-2020 建筑防火封堵应用技术标准/full.docx")
    # for element in elements:
    #     if element.category  == "Title":
    #         print(f"标题: {element.text}")
    # print(elements)
