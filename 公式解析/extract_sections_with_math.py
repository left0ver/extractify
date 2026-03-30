import re
from typing import List, Dict, Tuple
from pathlib import Path


def find_math_blocks(lines: List[str]) -> List[Tuple[int, int]]:
    """
    找出所有 $$ ... $$ 的公式块，返回 [(start_line, end_line), ...]
    行号为 0-based
    """
    math_blocks = []
    in_block = False
    start = None

    for i, line in enumerate(lines):
        if re.match(r"^\s*\$\$\s*$", line):
            if not in_block:
                start = i
                in_block = True
            else:
                math_blocks.append((start, i))
                in_block = False
                start = None

    return math_blocks


def is_boundary_line(line: str) -> bool:
    """
    判断一行是否是边界行：
    去掉左侧空白后，第一个字符是数字或 #、(、（
    """
    stripped = line.lstrip()
    return bool(stripped) and (
        stripped[0].isdigit()
        or stripped[0] == "#"
        or stripped[0] == "("
        or stripped[0] == "（"
        or stripped[0:2] == "$$"
    )


def find_section_by_math_block(
    lines: List[str], block_start: int, block_end: int
) -> Tuple[int, int]:
    """
    根据公式块位置，向上/向下找边界
    返回 (section_start, section_end)
    含义：
      - section_start: 包含
      - section_end:   不包含
    """
    # 向上找
    upper = 0
    for i in range(block_start - 1, -1, -1):
        if is_boundary_line(lines[i]):
            upper = i
            break

    # 向下找
    lower = len(lines)
    for i in range(block_end + 1, len(lines)):
        if is_boundary_line(lines[i]):
            lower = i
            break

    return upper, lower


# def merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
#     """
#     合并重叠区间，避免多个公式块落在同一段内容里时重复提取
#     区间格式：[start, end) 对应 (start, end)
#     """
#     if not ranges:
#         return []

#     ranges = sorted(ranges, key=lambda x: x[0])
#     merged = [ranges[0]]

#     for cur_start, cur_end in ranges[1:]:
#         last_start, last_end = merged[-1]
#         if cur_start <= last_end:
#             merged[-1] = (last_start, max(last_end, cur_end))
#         else:
#             merged.append((cur_start, cur_end))

#     return merged


def extract_sections_with_math(md_text: str) -> Dict:
    """
    返回：
    1. 所有 $$ 公式块位置
    2. 根据公式块扩展得到的段落范围
    3. 最终提取出的文本内容
    """
    lines = md_text.splitlines()
    math_blocks = find_math_blocks(lines)

    section_ranges = []
    for start, end in math_blocks:
        sec_start, sec_end = find_section_by_math_block(lines, start, end)
        section_ranges.append((sec_start, sec_end))

    # 合并重复或重叠段落，去掉了，不合并
    # merged_sections = merge_ranges(section_ranges)
    # merged_sections = section_ranges
    extracted_texts = []
    for sec_start, sec_end in section_ranges:
        extracted_texts.append(
            {
                "start_line": sec_start + 1,  # 转成 1-based，便于看
                "end_line": sec_end,  # 这里是“最后一行的下一行”的 1-based 前位置
                "content": "\n".join(lines[sec_start:sec_end]),
            }
        )

    math_block_info = [
        {"block_start_line": start + 1, "block_end_line": end + 1}
        for start, end in math_blocks
    ]

    return {"math_blocks": math_block_info, "sections": extracted_texts}


if __name__ == "__main__":
    test_markdow_path = Path(
        "data/规范pdf_非clean/minerU_parser_outputs/GB 50015-2019 建筑给水排水设计标准/full.md"
    )
    with open(
        test_markdow_path,
        "r",
        encoding="utf-8",
    ) as f:
        md_text = f.read()

    result = extract_sections_with_math(md_text)

    print("=== 公式块位置 ===")
    for item in result["math_blocks"]:
        print(item)
    save_path = (
        Path("公式解析/extracted_result") / f"{test_markdow_path.parent.stem}.md"
    )
    with open(save_path, "w", encoding="utf-8") as f:
        for sec in result["sections"]:
            # f.write(f"\n--- section (line {sec['start_line']} ~ {sec['end_line']}) ---\n")
            f.write(sec["content"])
            f.write("\n")
            f.write("-" * 80)
            f.write("\n")
    # print("\n=== 提取出的内容 ===")
    # for i, sec in enumerate(result["sections"], 1):
    #     print(f"\n--- section {i} (line {sec['start_line']} ~ {sec['end_line']}) ---")
    #     print(sec["content"])
