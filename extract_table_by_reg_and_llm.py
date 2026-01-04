import re
import json
from bs4 import BeautifulSoup

# import os.path as path
from pathlib import Path

# import pypandoc
from convert_docx2html import convert_docx_to_html
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from tqdm import tqdm

from convert_docx2html import convert_docx_to_html
import re
import json_repair
from tenacity import (
    retry,
    stop_after_attempt,
    wait_fixed,
    wait_exponential,
    retry_if_exception_type,
)

load_dotenv()


def merge_table(table1: str, table2: str):
    # 使用BeautifulSoup解析表格HTML
    soup1 = BeautifulSoup(table1, "html.parser")
    soup2 = BeautifulSoup(table2, "html.parser")

    # 找到两个表格的tbody部分
    tbody1 = soup1.find("tbody")
    tbody2 = soup2.find("tbody")

    rows_to_move = tbody2.find_all("tr", recursive=False)

    # 如果第二个表格第一行是 th，或者文本内容与第一个表的第一行完全一致,即表示是表头,将该行移除掉
    if rows_to_move:
        first_row_cells = rows_to_move[0].find_all(["td", "th"])
        # 简单的启发式检查：如果这一行包含 'th' 标签，往往是表头，需要跳过
        if any(cell.name == "th" for cell in first_row_cells):
            print("提示：检测到第二个表格包含表头,移除掉第二个表格的第一行", flush=True)
            rows_to_move = rows_to_move[1:]

        # 判断文本内容是否与表1第一行完全一致
        if rows_to_move:
            first_row_text = "".join(
                cell.get_text(strip=True)
                for cell in rows_to_move[0].find_all(["td", "th"])
            )
            first_table_first_row = tbody1.find_all("tr", recursive=False)[0]
            first_table_first_row_text = "".join(
                cell.get_text(strip=True)
                for cell in first_table_first_row.find_all(["td", "th"])
            )

            first_row_text = first_row_text.replace(" ", "")
            first_table_first_row_text = first_table_first_row_text.replace(" ", "")

            if first_row_text == first_table_first_row_text:
                print(
                    "提示：检测到第二个表格的第一行与第一个表格相同，移除掉第二个表格的第一行",
                    flush=True,
                )
                rows_to_move = rows_to_move[1:]

    for row in rows_to_move:
        tbody1.append(row)
    # 返回合并后的表格HTML
    return str(soup1)


# @retry()
def assert_is_same_table_by_llm(table1: str, table2: str) -> bool:
    """
    使用llm判断两个表格是否是同一个表格
    """
    prompt_template = """假如你是一个文档处理专家,我会给你两个表格,你需要判断下面的两个表格是否属于同一个表格。你可以先尝试将两个表格拼接起来,如果能够拼接起来,则说明是同一个表格,否则则说明不是同一个表格.
## 输出格式
请你以json的格式输出结果
```json
{
    "is_same_table": bool # 如果是同一个表格则为true,否则为false
}
```
## 表格1
{{table1}}

## 表格2
{{table2}}
"""
    prompt = ChatPromptTemplate.from_template(
        prompt_template, template_format="mustache"
    )
    deepseek_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-R1",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ["DEEPSEEK_BASE_URL"],
        # temperature=0.0,
        # timeout=2000,
    )
    llm = deepseek_llm
    parser = JsonOutputParser()
    chain = prompt | llm
    res = chain.invoke({"table1": table1, "table2": table2}).content
    pattern = r"<think>.*?</think>"
    res = re.sub(pattern, "", res, flags=re.DOTALL).strip()
    res = parser.parse(res)
    print(res, flush=True)
    is_same_table = res["is_same_table"]
    return is_same_table


def assert_is_same_table(
    table1: str,
    table2: str,
    table1_position: list,
    table2_position: list,
    all_html_str: str,
) -> bool:
    """
    根据表的第一行(表头)判断两个表是否是同一个表格,如果第一行的文字相同,则是同一个表格,否则不是
    可以优化的点:只要90%的文字相同,就认为是同一个表格,防止有些时候表2的表头会出现错别字,使用最长公共子序列的算法进行判断
    """
    soup1 = BeautifulSoup(table1, "html.parser")
    soup2 = BeautifulSoup(table2, "html.parser")

    # 找到两个表格的tbody部分
    tbody1 = soup1.find("tbody")
    tbody2 = soup2.find("tbody")
    table1_rows = tbody1.find_all("tr", recursive=False)
    table2_rows = tbody2.find_all("tr", recursive=False)
    table1_first_row_text = "".join(
        cell.get_text(strip=True) for cell in table1_rows[0].find_all(["td", "th"])
    )
    table2_first_row_text = "".join(
        cell.get_text(strip=True) for cell in table2_rows[0].find_all(["td", "th"])
    )

    table1_first_row_text = table1_first_row_text.replace(" ", "")
    table2_first_row_text = table2_first_row_text.replace(" ", "")

    if table1_first_row_text == table2_first_row_text:
        return True

    # LLM 判断是否是同一个表
    table1_start, table1_end = table1_position[0], table1_position[1]
    table2_start, table2_end = table2_position[0], table2_position[1]

    if (table2_start - table1_end) < 200:
        # LLM判断是否要
        return assert_is_same_table_by_llm(table1, table2)

    return False


def extract_tables_from_html(html_content: str):
    """
    从html内容中提取所有的表格,并返回表格的html代码和表格在html中的位置
    """
    soup = BeautifulSoup(html_content, "html.parser")
    tables = soup.find_all("table")
    output_table_obj_list = []
    html_str = str(soup)
    # 获取所有的table
    for table in tables:
        start = html_str.find(str(table))
        end = start + len(str(table))
        table_position = (start, end)
        output_table_obj_list.append(
            {"html": str(table), "table_position": table_position}
        )

    while True:
        for i in range(len(output_table_obj_list) - 1):
            current_table_end = output_table_obj_list[i]["table_position"][1]
            next_table_start = output_table_obj_list[i + 1]["table_position"][0]
            between_text = html_str[current_table_end:next_table_start]

            # 判断下一个表的表头是否和当前表的表头相同，或者between_text中是否包含“续表”
            # 判断两个表之间是否包含续表，包含的的话则合并
            if re.search(r"续表", between_text):
                merged_start = output_table_obj_list[i]["table_position"][0]
                merged_end = output_table_obj_list[i + 1]["table_position"][1]
                output_table_obj_list[i]["html"] = merge_table(
                    output_table_obj_list[i]["html"],
                    output_table_obj_list[i + 1]["html"],
                )
                output_table_obj_list[i]["table_position"] = (merged_start, merged_end)
                del output_table_obj_list[i + 1]
                break  # 重新开始检查

        if i >= len(output_table_obj_list) - 2:
            break  # 如果没有合并操作，退出循环

    # 清除html中的换行符
    for i, table_obj in enumerate(output_table_obj_list):
        table_obj["html"] = table_obj["html"].replace("\n", "")
    # 提取前后内容
    """
        1. table的表编号和表名在表的前面,因此我们提取表的前面5个标签的内容,如果遇到table标签则停止
        2. 表格的注通常在表格的后面,注的内容通常比较长,因此我们提取表格后面的15个标签的内容,如果遇到table标签则停止
    """
    for table_obj in output_table_obj_list:
        start, end = table_obj["table_position"]
        pre_content = html_str[:start]
        post_content = html_str[end:]

        pre_soup = BeautifulSoup(pre_content, "html.parser")
        pre_tags = pre_soup.find_all(recursive=False)

        pre_content = ""
        for pre_tag in pre_tags[-5:][::-1]:
            if pre_tag.name == "table":
                break
            pre_content = str(pre_tag) + pre_content
        table_obj["pre_content"] = pre_content.strip()

        post_soup = BeautifulSoup(post_content, "html.parser")
        post_tags = post_soup.find_all(recursive=False)
        post_content = ""
        for post_tag in post_tags[:15]:
            if post_tag.name == "table":
                break
            post_content += str(post_tag)
        table_obj["post_content"] = post_content.strip()
    return output_table_obj_list


def extract_table_from_docx(docx_path):
    docx_file_path = docx_path
    html_save_file_path = (
        Path(docx_file_path).parent
        / "reg_llm_parser_outputs_new_version"
        / f"{Path(docx_file_path).stem}.html"
    )
    json_save_file_path = (
        Path(docx_file_path).parent
        / "reg_llm_parser_outputs_new_version"
        / f"{Path(docx_file_path).stem}.json"
    )
    if json_save_file_path.exists():
        return
    html_content, spilt_points = convert_docx_to_html(
        docx_file_path, html_save_file_path, False
    )

    table_list = extract_tables_from_html(html_content)
    with open(json_save_file_path, "w", encoding="utf-8") as f:
        json.dump(table_list, f, ensure_ascii=False, indent=4)


def extract_all_table(data_dir_path):
    data_dir = Path(data_dir_path)
    docx_files = list(data_dir.glob("*.docx"))
    output_dir = "data/规范word_非clean/reg_llm_parser_outputs_new_version"
    docx_files = [
        file
        for file in docx_files
        if "实施指南" not in file.name
        and not Path(output_dir, f"{file.stem}.json").exists()
    ]

    for docx_file in tqdm(docx_files):
        print(f"Processing file: {docx_file}", flush=True)
        extract_table_from_docx(docx_file)


def merge_table_from_json(json_file, html_file):
    # 合并table
    with open(json_file, "r", encoding="utf-8") as f:
        output_table_obj_list = json.load(f)
    with open(html_file, "r", encoding="utf-8") as f:
        html_str = f.read()

    while True:
        for i in range(len(output_table_obj_list) - 1):
            current_table_end = output_table_obj_list[i]["table_position"][1]
            next_table_start = output_table_obj_list[i + 1]["table_position"][0]
            between_text = html_str[current_table_end:next_table_start]

            # 判断下一个表的表头是否和当前表的表头相同，或者between_text中是否包含“续表”
            if re.search(r"续表", between_text) or assert_is_same_table(
                output_table_obj_list[i]["html"],
                output_table_obj_list[i + 1]["html"],
                output_table_obj_list[i]["table_position"],
                output_table_obj_list[i + 1]["table_position"],
                html_str,
            ):
                merged_start = output_table_obj_list[i]["table_position"][0]
                merged_end = output_table_obj_list[i + 1]["table_position"][1]
                output_table_obj_list[i]["html"] = merge_table(
                    output_table_obj_list[i]["html"],
                    output_table_obj_list[i + 1]["html"],
                )
                output_table_obj_list[i]["table_position"] = (merged_start, merged_end)
                del output_table_obj_list[i + 1]
                break  # 重新开始检查

        if i >= len(output_table_obj_list) - 2:
            break  # 如果没有合并操作，退出循环

    # 清除html中的换行符和空格
    for i, table_obj in enumerate(output_table_obj_list):
        table_obj["html"] = table_obj["html"].replace("\n", "")


@retry()
def opimize_table_by_llm(table_html: str):
    """
    一些表格的格式通常有时候不是很好,这里调用llm对表格进行优化,主要是修正表格的格式错误
    Gemini的修正效果比较好,如果有条件可以使用Gemini
    # NOTICE:
    1. 这个并不是一定要有的,可以不需要这一步,直接使用第一步提取的表格
    """
    gemini_llm = ChatOpenAI(
        # model="【官方高速率-2💰】gemini-2.5-pro",
        # model ="【高速-穿甲破限-4💰】gemini-2.5-pro",
        # model="【官方高速率-2💰】gemini-2.5-flash",
        model="【官方高速率-4💰】gemini-3-pro",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        # streaming=True
        # temperature=0.0,
        # reasoning_effort ="low", # medium
        # timeout= 2000,
        # extra_body= {
        #     ""}
    )

    my_gemini = ChatOpenAI(
        model="gemini-2.5-pro",
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=os.environ["GEMINI_BASE_URL"],
        # temperature=0.0,
        # timeout= 2000,
    )

    deepseek_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-R1",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ["DEEPSEEK_BASE_URL"],
        # temperature=0.0,
        # timeout=2000,
    )

    krypto_llm = ChatOpenAI(
        model="gemini-2.5-pro",
        # model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )

    modelscope_llm = ChatOpenAI(
        # model="deepseek-ai/DeepSeek-V3.2",
        model="deepseek-ai/DeepSeek-R1-0528",
        # model="Qwen/Qwen3-235B-A22B-Instruct-2507",
        # model="Qwen/Qwen3-235B-A22B-Thinking-2507"
        api_key=os.environ["MODELSCOPE_API_KEY"],
        base_url=os.environ["MODELSCOPE_BASE_URL"],
    )

    llm = deepseek_llm
    prompt_template = """这个html的表格可能有格式错误，请你分析其中可能存在的格式错误并修正，文字内容没有错误，你不需要修改文字内容，只可能存在格式错误，请你分析其中可能存在的格式错误并修正，给出修正之后的html的代码
## 原表格
{{table_html}}
## 输出格式
你只需要返回你修改之后的表格即可以<table>开头,以</table>结尾的html代码,不需要其他多余的内容
"""
    prompt = ChatPromptTemplate.from_template(
        prompt_template, template_format="mustache"
    )
    chain = prompt | llm

    pattern = r"<think>.*?</think>"

    res = chain.invoke(
        {
            "table_html": table_html,
        }
    ).content
    res = re.sub(pattern, "", res, flags=re.DOTALL).strip()

    pattern_table = r"<table.*?>.*?</table>"
    res_table = re.search(pattern_table, res, flags=re.DOTALL)
    if not res_table:
        raise Exception("没有找到table标签")
    res_table = res_table[0].replace("\n", "")
    return res_table


def opimize_table_for_one_file(table_json_file):
    table_json_path = Path(table_json_file)
    with open(table_json_path, "r", encoding="utf-8") as f:
        table_list = json.load(f)

    for i, table_obj in enumerate(tqdm(table_list)):
        if "html_optimized" in table_obj and table_obj["html_optimized"] != "":
            continue
        table_html = table_obj["html"]
        optimized_table_html = opimize_table_by_llm(table_html)
        table_obj["html_optimized"] = optimized_table_html
        with open(table_json_path, "w", encoding="utf-8") as f:
            json.dump(table_list, f, ensure_ascii=False, indent=4)


def opimize_table_for_all():
    data_dir = Path("data/规范word_非clean/reg_llm_parser_outputs_new_version")
    table_json_files = list(data_dir.glob("*.json"))
    unprocessed_table_files = []
    for table_json_file in table_json_files:
        with open(table_json_file, "r", encoding="utf-8") as f:
            table_list = json.load(f)
        all_processed = True
        for item in table_list:
            if "html_optimized" not in item or item["html_optimized"] == "":
                all_processed = False
                unprocessed_table_files.append(table_json_file)
                break
        if all_processed:
            print(f"All tables optimized in file: {table_json_file}", flush=True)
    for table_json_file in tqdm(unprocessed_table_files, ascii=True):
        print(f"Processing file: {table_json_file}", flush=True)
        opimize_table_for_one_file(table_json_file)


def generate_table_name_notes_by_llm(table_html, pre_content, post_content):
    """
    根据第一步提取的表格的内容,表格前面的内容,表格后面的内容,调用llm提取表格的表名和注的信息
    1. 根据表格前面的内容提取表名和表编号
    2. 根据表格后面的内容提取注的信息
    NOTICE:
    主要是由于正则表达式不够通用,无法覆盖所有的情况,有些表格的表编号和表名格式比较复杂,并不是很统一,因此这部分使用LLM来处理效果会比较好
    """
    gemini_llm = ChatOpenAI(
        # model="【官方高速率-2💰】gemini-2.5-pro",
        # model ="【高速-穿甲破限-4💰】gemini-2.5-pro",
        # model="【官方高速率-2💰】gemini-2.5-flash",
        model="【官方高速率-4💰】gemini-3-pro",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        # streaming=True
        # temperature=0.0,
        # reasoning_effort ="low", # medium
        # timeout= 2000,
        # extra_body= {
        #     ""}
    )

    my_gemini = ChatOpenAI(
        model="gemini-2.5-pro",
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=os.environ["GEMINI_BASE_URL"],
        # temperature=0.0,
        # timeout= 2000,
    )

    deepseek_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-R1",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ["DEEPSEEK_BASE_URL"],
        # temperature=0.0,
        # timeout=2000,
    )

    krypto_llm = ChatOpenAI(
        # model="gemini-2.5-pro",
        model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )

    modelscope_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-V3.2",
        # model="deepseek-ai/DeepSeek-R1-0528",
        # model="Qwen/Qwen3-235B-A22B-Instruct-2507",
        # model="Qwen/Qwen3-235B-A22B-Thinking-2507"
        api_key=os.environ["MODELSCOPE_API_KEY"],
        base_url=os.environ["MODELSCOPE_BASE_URL"],
    )

    llm = deepseek_llm

    prompt_template = """你是一个消防AI助手,我会给你一个html格式的表格,表格前面的部分内容以及表格后面的部分内容.你需要完成的任务和输出格式如下:
## 你需要完成的任务
1. 在表格前面的部分内容中查看是否有表的编号和表名,如果有,则提取出来
2. 在表格前面的部分内容中查看是否有表格相关的附注的内容,该部分内容以注:开头,如果有,则提取出来
 
## 输出格式
```json
  {
    "table_index":str,# 表格编号,如果没有则为空字符串
    "table_name":str,#表格名称,如果没有则为空字符串
    "notes": str, #表格的注的内容,注的内容通常以注:开头,如果没有注则为空字符串
  }
```
## 表格前面的部分内容
{{pre_content}}
## 表格的内容
{{table_html}}
## 表格后面的部分内容
{{post_content}}
"""
    prompt = ChatPromptTemplate.from_template(
        prompt_template, template_format="mustache"
    )
    chain = prompt | llm
    parser = JsonOutputParser()
    pattern = r"<think>.*?</think>"
    res = chain.invoke(
        {
            "table_html": table_html,
            "pre_content": pre_content,
            "post_content": post_content,
        }
    ).content
    res = re.sub(pattern, "", res, flags=re.DOTALL).strip()
    res = json_repair.repair_json(res)
    generate_obj = parser.parse(res)

    return generate_obj


@retry()
def generate_table_in_one_file(table_json_file):
    table_json_path = Path(table_json_file)
    with open(table_json_path, "r", encoding="utf-8") as f:
        table_list = json.load(f)

    for i, table_obj in enumerate(tqdm(table_list)):
        table_html = (
            table_obj["html_optimized"]
            if "html_optimized" in table_obj and table_obj["html_optimized"] != ""
            else table_obj["html"]
        )
        pre_content = table_obj["pre_content"]
        post_content = table_obj["post_content"]
        if (
            "table_index" in table_obj
            and "table_name" in table_obj
            and "notes" in table_obj
        ):
            continue
        generate_obj = generate_table_name_notes_by_llm(
            table_html, pre_content, post_content
        )
        if generate_obj["table_index"].strip() != "" and not generate_obj[
            "table_index"
        ].startswith("表"):
            table_obj["table_index"] = "表" + generate_obj["table_index"]
        else:
            table_obj["table_index"] = generate_obj["table_index"]
        table_obj["table_name"] = generate_obj["table_name"]
        table_obj["notes"] = generate_obj["notes"]
        with open(table_json_path, "w", encoding="utf-8") as f:
            json.dump(table_list, f, ensure_ascii=False, indent=4)


def generate_table_name_notes_for_all():
    data_dir = Path("data/规范word_非clean/reg_llm_parser_outputs_new_version")
    table_json_files = list(data_dir.glob("*.json"))
    unprocessed_table_files = []
    for table_json_file in table_json_files:
        with open(table_json_file, "r", encoding="utf-8") as f:
            table_list = json.load(f)
        all_processed = True
        for item in table_list:
            if (
                "table_index" not in item
                or "table_name" not in item
                or "notes" not in item
            ):
                all_processed = False
                unprocessed_table_files.append(table_json_file)
                break
        if all_processed:
            print(f"All tables processed in file: {table_json_file}", flush=True)
    for table_json_file in tqdm(unprocessed_table_files, ascii=True):
        print(f"Processing file: {table_json_file}", flush=True)
        generate_table_in_one_file(table_json_file)


if __name__ == "__main__":
    # docx_file_path = "data/规范word_非clean/GB50015-2019建筑给水排水设计标准.docx"
    # save_file_path = "data/规范word_非clean/reg_llm_parser_outputs_new_version/GB50015-2019建筑给水排水设计标准.html"
    # html_content, spilt_points = convert_docx_to_html(
    #     docx_file_path, save_file_path, False
    # )
    # output_table_obj_list = extract_tables_from_html(html_content)
    # print(output_table_obj_list)
    # extract_all_table("data/规范word_非clean")
    generate_table_name_notes_for_all()
    # extract_table_from_docx("data/规范word_非clean/GB+50166-2019+火灾自动报警系统施工及验收标准.docx")
    # extract_table_from_docx("data/规范word_非clean/建筑防火通用规范GB55037-2022实施指南.docx")
    # opimize_table_for_one_file("data/规范word_非clean/reg_llm_parser_outputs_new_version/建筑防火通用规范GB55037-2022实施指南_gemini.json")
    # opimize_table_for_all()
    # generate_table_name_notes_for_all()
    # generate_table_in_one_file("data/规范word_非clean/reg_llm_parser_outputs_new_version/建筑防火通用规范GB55037-2022实施指南.json")
