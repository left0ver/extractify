from bs4 import BeautifulSoup
import pypandoc
from typing import Tuple


def convert_docx_to_html(
    docx_path, save_html_path, is_insert_style
) -> Tuple[str, list[int]]:
    html_content = pypandoc.convert_file(docx_path, "html")
    soup = BeautifulSoup(html_content, "html.parser")
    if is_insert_style:
        # 添加固定的style内容到HTML开头

        if not soup.head:
            soup.insert(0, soup.new_tag("head"))

        style_tag = soup.new_tag("style")
        style_tag.string = """
      table {
        border-collapse: collapse;
        width: 100%;
        margin: 20px 0;
      }
      th, td {
        border: 1px solid #ddd;
        padding: 8px;
        text-align: left;
      }
      th {
        background-color: #f2f2f2;
        font-weight: bold;
      }
      """
        soup.head.append(style_tag)

    # 2. 遍历所有 strong 标签
    for tag in soup.find_all("strong"):
        text = tag.get_text()
        # 去除所有加粗
        tag.unwrap()
        # 并去掉换行符
        text = text.replace("\n", " ")

    for tag in soup.find_all("blockquote"):
        tag.unwrap()

    for tag in soup.find_all("img"):
        tag.unwrap()

    for tag in soup.find_all("a"):
        tag.unwrap()

    for tag in soup.find_all(True):
        if "style" in tag.attrs:
            del tag.attrs["style"]
        

    # for tag in soup.find_all("style"):    
    # 3. 输出
    # print(soup.prettify())
    # 将HTML内容分为3个部分，但不在table中切分
    html_str = str(soup)

    # 找到所有table的位置
    tables = soup.find_all("table")
    table_positions = []
    for table in tables:
        start = html_str.find(str(table))
        end = start + len(str(table))
        table_positions.append((start, end))

    # 计算HTML总长度并找到合适的分割点
    total_length = len(html_str)
    target_parts = 6
    approximate_part_size = total_length // target_parts

    split_points = []
    for i in range(1, target_parts):
        target_pos = approximate_part_size * i

        # 在目标位置附近找到合适的分割点（避开table区域）
        best_pos = target_pos
        for pos in range(
            max(0, target_pos - 3000), min(total_length, target_pos + 3000)
        ):
            # 检查这个位置是否在table内部
            in_table = False
            for table_start, table_end in table_positions:
                # if table_start - 500 <= pos <= table_end + 500:
                #     in_table = True
                #     break
                if table_start<= pos <= table_end:
                    in_table = True
                    break

            # if not in_table:
            #     best_pos = pos
            #     break
            if not in_table and html_str[pos:pos+1] == '>':
              best_pos = pos + 1
              break

        split_points.append(best_pos)

    # 根据分割点分割HTML
    # parts = []
    # start = 0
    # for split_point in split_points:
    #   parts.append(html_str[start:split_point])
    #   start = split_point
    # parts.append(html_str[start:])

    # 保存分割后的部分
    # for i, part in enumerate(parts):
    #   part_path = save_html_path.replace('.html', f'_part{i+1}.html')
    #   with open(part_path, 'w', encoding='utf-8') as f:
    #     f.write(part)

    with open(save_html_path, "w", encoding="utf-8") as f:
        f.write(str(soup))

    return str(soup), split_points


if __name__ == "__main__":
    convert_docx_to_html(
        "data/规范word_非clean/GB 50151-2010 泡沫灭火系统设计规范.docx",
        "data/规范word_非clean/GB 50151-2010 泡沫灭火系统设计规范.html",
    )
