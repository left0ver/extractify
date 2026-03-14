import os
from pathlib import Path

from docx import Document
import glob
from tqdm import tqdm

def remove_all_floating_objects(input_path, output_path):
    """
    移除 docx 文档中所有的浮动对象（即移除所有的锚点）。
    这会删除：文本框、浮动图片、形状、SmartArt 等。
    """
    doc = Document(input_path)

    # 获取文档主体 XML 元素
    body = doc.element.body

    # 计数器
    removed_count = 0

    # 定义需要查找并删除的标签列表
    # w:drawing -> 现代 Word 图形（文本框、图片等）
    # w:pict    -> 旧版 VML 图形
    # v:shape   -> 具体的形状元素
    tags_to_remove = [".//w:drawing", ".//w:pict", ".//w:shape"]

    for xpath_query in tags_to_remove:
        # 查找所有符合标签的元素
        elements = body.xpath(xpath_query)

        for el in elements:
            # 找到父节点并移除当前节点
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
                removed_count += 1

    print(f"清理完成！共移除了 {removed_count} 个浮动对象。")

    # 保存结果
    doc.save(output_path)
    print(f"文件已保存为: {output_path}")


def remove_floating_object_from_dir(docx_dir):
    docx_files = glob.glob(docx_dir + "/*.docx")
    for filename in tqdm(docx_files):
        print(f"processing file: {filename}")
        remove_all_floating_objects(filename, filename)


# --- 执行部分 ---
if __name__ == "__main__":
    # 替换为你的文件名
    # input_file = "data/规范word_非clean/GB 51309-2018消防应急照明和疏散指示系统技术标准.docx"
    # output_file = "111.docx"

    # remove_all_floating_objects(input_file, output_file)
    remove_floating_object_from_dir("data/规范word_非clean")
