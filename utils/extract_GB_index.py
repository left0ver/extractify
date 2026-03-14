import re


def extract_GB_from_html(html_content: str) -> str:
    """
    从给定的 HTML 内容中提取国标编号 (GB 标准号)。

    参数:
    html_content (str): 包含国标编号的 HTML 内容。

    返回:
    str: 提取到的国标编号，如果未找到则返回空字符串。
    """
    first_ten_lines_str = "\n".join(html_content.splitlines()[:10])
    pattern = r"GB(?:/[TZ])?\s*\d+-\d{4}"
    match = re.search(pattern, first_ten_lines_str)
    if match:
        return match.group()
    return ""


if __name__ == "__main__":
    html_content = """<p>中华人民共和国国家标准</p>
<p>建筑设计防火规范</p>
<p>Code for fire protection design of buildings</p>
<p>GB 50016-2014</p>
<p>主编部门：中华人民共和国公安部</p>
<p>批准部门：中华人民共和国住房和城乡建设部</p>
<p>发布日期：2014年8月27日</p>
<p>施行日期：2015年5月1日</p>
<p>中华人民共和国住房和城乡建设部公告</p>
<p>2018 第35号</p>"""
    res = extract_GB_from_html(html_content)
    print(res)
