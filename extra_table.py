import re
import json
from bs4 import BeautifulSoup
# import os.path as path
from pathlib import Path
import pypandoc
from convert_docx2html import convert_docx_to_html
# 假设您的文件内容存储在 file_content 变量中
# 为了演示，这里留空，您只需将读取文件的代码放在这里即可
# with open('pandoc_output.html', 'r', encoding='utf-8') as f:
#     file_content = f.read()

def extract_tables_and_notes(html_content):
    """
    提取HTML中的所有表格以及紧随其后的'注'内容
    """
    
    # 1. 定义提取表格的正则 (忽略大小写)
    # 使用 finditer 可以按顺序找到所有表格的位置
    table_pattern = re.compile(r'(<table\b[^>]*>[\s\S]*?</table>)', re.IGNORECASE)
    
    # 2. 定义判断“注”开始的正则 (匹配 <p>注：...)
    note_start_pattern = re.compile(r'^\s*<p>.*?注[：:]', re.IGNORECASE)
    
    # 3. 定义“注”的后续行正则 (匹配 <p>1. ... 或 <p>(1) ...)
    # 用于识别多行注脚的情况
    note_cont_pattern = re.compile(r'^\s*<p>\s*(?:[1-9]\d?|[（(]\d+[)）])\.', re.IGNORECASE)

    results = []
    
    # 找到所有表格的匹配对象
    matches = list(table_pattern.finditer(html_content))
    
    for i, match in enumerate(matches):
        table_html = match.group(1)
        end_pos = match.end()
        
        # 确定搜索注脚的范围：从当前表格结束到下一个表格开始（或文件末尾）
        if i + 1 < len(matches):
            next_start = matches[i+1].start()
            search_text = html_content[end_pos:next_start]
        else:
            search_text = html_content[end_pos:]
            
        notes = []
        
        # 将表格后的文本按 <p> 标签分割处理，寻找注脚
        # 这里使用简单的字符串切分或正则切分来遍历段落
        paragraphs = re.findall(r'(<p>[\s\S]*?</p>)', search_text)
        
        in_note_block = False
        
        for p in paragraphs:
            # 检查是否是注脚的开始
            if note_start_pattern.match(p):
                in_note_block = True
                notes.append(p)
                continue
            
            # 如果已经在注脚块中，检查是否是注脚的延续（例如 "2. ...", "3. ..."）
            if in_note_block:
                # 检查是否符合序号格式
                if note_cont_pattern.match(p):
                    notes.append(p)
                else:
                    # 如果遇到不符合序号格式的段落（可能是下一节标题，如 "3.3.2..."），停止捕获
                    break
        
        # 将提取结果存入列表
        results.append({
            "table_index": i + 1,
            "table_html": table_html, # 这里是完整的表格HTML
            "notes_html": "\n".join(notes) if notes else "无"
        })

    return results

def extract_tables_strict(html_text):
    soup = BeautifulSoup(html_text, 'html.parser')
    tables = soup.find_all('table')
    
    result_list = []
    
    # --- 正则表达式定义 ---
    
    # 1. 匹配“注”的开始
    # 例如： "注：" 或 "注:"
    regex_note_start = re.compile(r'^\s*注[：:]')
    
    # 2. 匹配注脚内的列表项
    # 例如： "1.", "2.", "(1)", "1)"
    # 注意：这里我们只匹配简单的序号，不匹配像 3.5.3 这种复杂的
    regex_note_item = re.compile(r'^\s*(?:[1-9]\d?|[（(]\d+[)）])[\.．、\s]')
    
    # 3. [关键改进] 匹配章节标题编号（阻断器）
    # 只要行首是 "数字.数字" (如 3.5, 3.5.3) 格式，就认为是正文标题，必须停止捕获
    # 逻辑：数字 + 点 + 数字
    regex_section_header = re.compile(r'^\s*\d+\.\d+')
    
    # 4. 其他常见的非注脚阻断词（可视情况添加）
    # 比如遇到 "表3.5.4" 这种图表标题
    regex_table_caption = re.compile(r'^\s*表\s*\d+')

    for idx, table in enumerate(tables):
        notes = []
        sibling = table.next_sibling
        
        in_note_section = False
        
        while sibling:
            # 跳过空行或非标签元素
            if sibling.name is None:
                sibling = sibling.next_sibling
                continue
            
            # 如果遇到明显的结构性标签，立即停止
            if sibling.name in ['table', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                break
            
            # 处理 <p> 标签内容
            if sibling.name == 'p':
                text = sibling.get_text(strip=True)
                
                # 如果是空段落，跳过（或者视为空行停止，这里选择跳过）
                if not text:
                    sibling = sibling.next_sibling
                    continue

                # --- 核心判断逻辑 ---

                # 优先级 1: 检查是否是阻断信号 (章节标题 3.5.3 或 表名)
                # 凡是像 3.5.3 这样有两个数字中间有点的，肯定是新章节，直接断开
                if regex_section_header.match(text) or regex_table_caption.match(text):
                    break

                # 优先级 2: 检查是否是“注”的开始
                if regex_note_start.match(text):
                    in_note_section = True
                    notes.append(text)
                
                # 优先级 3: 如果已经在注的区域内，处理后续行
                elif in_note_section:
                    # 如果是列表项 (1. xxx)，加入注
                    if regex_note_item.match(text):
                        notes.append(text)
                    # 如果不是列表项，也不是章节标题，那可能是注的换行文本
                    # 但为了防止误判，如果这一行非常短或者看起来像正文，可以加额外判断
                    # 这里保持默认：只要没触发阻断信号，就认为是注的延续
                    else:
                        # 再次确认不是某种标题特征
                        if len(text) < 20 and not text.endswith(('。', '；', ';', '.')):
                            # 有可能是某种短标题，保险起见，停止
                            # (这行逻辑可选，取决于文档规范程度，国标通常正文都很长)
                            pass 
                        notes.append(text)
                
                # 优先级 4: 还没开始注，且当前行也不是注 -> 说明该表格没有注，或者注还没开始
                else:
                    # Pandoc输出中，注通常紧贴表格。如果第一行文字既不是注也不是空行，
                    # 那说明这个表格没有注（或者是正文），直接退出循环
                    break
            
            sibling = sibling.next_sibling

        # 封装数据
        table_data = {
            "id": idx + 1,
            # 这里保留HTML，方便后续处理格式
            "html": str(table),
            # 提取纯文本内容
            # "text_content": [row.get_text(strip=True, separator=' ') for row in table.find_all('tr')],
            "notes": notes
        }
        
        result_list.append(table_data)

    return result_list
def extract_tables_with_names_and_notes(html_text):
    soup = BeautifulSoup(html_text, 'html.parser')
    tables = soup.find_all('table')
    
    result_list = []
    
    # --- 正则表达式定义 ---
    
    # 1. [新增] 匹配表名
    # 特征：以 "表" 开头，后面紧跟数字 (如 "表3.1.1")
    regex_table_title = re.compile(r'^\s*表\s*\d+(?:\.\d+)*')
    
    # 2. 匹配“注”的开始
    regex_note_start = re.compile(r'^\s*注[：:]')
    
    # 3. 匹配注脚内的列表项 (1., (1))
    regex_note_item = re.compile(r'^\s*(?:[1-9]\d?|[（(]\d+[)）])[\.．、\s]')
    
    # 4. 章节标题阻断器 (如 3.5.3)
    regex_section_header = re.compile(r'^\s*\d+\.\d+')
    
    # 5. 表名阻断器 (防止注脚提取时把下一个表的标题吸进去)
    regex_next_table_caption = re.compile(r'^\s*表\s*\d+')

    for idx, table in enumerate(tables):
        
        # ==========================================
        # 步骤 1: 向上查找表名 (Previous Siblings)
        # ==========================================
        table_name = None
        prev_sibling = table.previous_sibling
        
        # 限制回溯步数，防止死循环或跑太远
        steps_back = 0
        max_steps = 10 
        
        while prev_sibling and steps_back < max_steps:
            # 跳过空行、换行符
            if prev_sibling.name is None:
                if str(prev_sibling).strip() == "":
                    prev_sibling = prev_sibling.previous_sibling
                    continue
            
            # 如果遇到标签
            # if prev_sibling.name == 'p':
            text = prev_sibling.get_text(strip=True)
            # 检查是否符合 "表x.x.x" 的格式
            if regex_table_title.match(text):
                table_name = text
                break # 找到了，停止向上找
            elif text:
                # 如果遇到了一段有文字的P，但不是表名（比如正文），说明这个表可能没有标题
                # 或者标题格式不规范。这里选择停止，防止匹配到上一段正文。
                break
            
            # 如果遇到了上一个表格，肯定停止
            if prev_sibling.name == 'table':
                break
                
            prev_sibling = prev_sibling.previous_sibling
            steps_back += 1

        # ==========================================
        # 步骤 2: 向下查找注 (Next Siblings) - (之前的逻辑)
        # ==========================================
        notes = []
        sibling = table.next_sibling
        in_note_section = False
        
        while sibling:
            if sibling.name is None:
                sibling = sibling.next_sibling
                continue
            
            # 遇到结构性标签停止
            if sibling.name in ['table', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                break
            
            if sibling.name == 'p':
                text = sibling.get_text(strip=True)
                if not text:
                    sibling = sibling.next_sibling
                    continue

                # 阻断逻辑：如果是章节号(3.5.3) 或 下一个表的标题(表3.5.4)
                if regex_section_header.match(text) or regex_next_table_caption.match(text):
                    break

                # 捕获逻辑
                if regex_note_start.match(text):
                    in_note_section = True
                    notes.append(text)
                elif in_note_section:
                    if regex_note_item.match(text):
                        notes.append(text)
                    else:
                        # 简单的非空文本也可能是注的换行
                        if len(text) < 50: # 简单启发式
                             notes.append(text)
                        else:
                             # 可能是正文了
                             break
                else:
                    # 表格紧贴的第一行不是注，说明无注
                    break
            
            sibling = sibling.next_sibling

        # ==========================================
        # 步骤 3: 封装数据
        # ==========================================
        table_data = {
            "id": idx + 1,
            "table_name": table_name if table_name else  "无",
            "html": str(table),
            # "text_content": [row.get_text(strip=True, separator=' ') for row in table.find_all('tr')],
            "notes": notes
        }
        
        result_list.append(table_data)

    return result_list

def extract_tables_with_merge_logic(html_text):
    soup = BeautifulSoup(html_text, 'html.parser')
    tables = soup.find_all('table')
    
    merged_tables = []
    
    # --- 正则表达式定义 ---
    
    # 1. [修改] 匹配表名，增加了对 "(?:续)?" 的支持，可以匹配 "表3.2.1" 或 "续表3.2.1"
    regex_table_title = re.compile(r'^\s*(?:续)?表\s*\d+(?:\.\d+)*')
    
    # 判定是否为续表的简单正则
    regex_is_continuation = re.compile(r'^\s*续表')
    
    # 2. 匹配“注”的开始
    regex_note_start = re.compile(r'^\s*注[：:]')
    
    # 3. 匹配注脚内的列表项 (1., (1))
    regex_note_item = re.compile(r'^\s*(?:[1-9]\d?|[（(]\d+[)）])[\.．、\s]')
    
    # 4. 章节标题阻断器
    regex_section_header = re.compile(r'^\s*\d+\.\d+')
    
    # 5. 表名阻断器
    regex_next_table_caption = re.compile(r'^\s*(?:续)?表\s*\d+')

    for idx, table in enumerate(tables):
        
        # ==========================================
        # 步骤 1: 向上查找表名
        # ==========================================
        table_name = None
        prev_sibling = table.previous_sibling
        
        steps_back = 0
        max_steps = 10 
        
        while prev_sibling and steps_back < max_steps:
            if prev_sibling.name is None:
                if str(prev_sibling).strip() == "":
                    prev_sibling = prev_sibling.previous_sibling
                    continue
            
            text = prev_sibling.get_text(strip=True)
            
            # 检查是否是表名
            if regex_table_title.match(text):
                table_name = text
                break 
            elif text:
                # 遇到非空文本但不是表名，停止查找
                break
            
            if prev_sibling.name == 'table':
                break
                
            prev_sibling = prev_sibling.previous_sibling
            steps_back += 1

        # ==========================================
        # 步骤 2: 向下查找注
        # ==========================================
        notes = []
        sibling = table.next_sibling
        in_note_section = False
        
        while sibling:
            if sibling.name is None:
                sibling = sibling.next_sibling
                continue
            
            if sibling.name in ['table', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                break
            
            if sibling.name == 'p':
                text = sibling.get_text(strip=True)
                if not text:
                    sibling = sibling.next_sibling
                    continue

                if regex_section_header.match(text) or regex_next_table_caption.match(text):
                    break

                if regex_note_start.match(text):
                    in_note_section = True
                    notes.append(text)
                elif in_note_section:
                    if regex_note_item.match(text):
                        notes.append(text)
                    else:
                        if len(text) < 100: 
                             notes.append(text)
                        else:
                             break
                else:
                    break
            
            sibling = sibling.next_sibling

        # ==========================================
        # 步骤 3: 判断是合并还是新增
        # ==========================================
        
        is_continuation = False
        if table_name and regex_is_continuation.match(table_name):
            is_continuation = True
        
        # 只有当之前有表格，且当前被识别为续表时，才进行合并
        if is_continuation and len(merged_tables) > 0:
            last_entry = merged_tables[-1]
            
            # --- HTML 合并逻辑 ---
            # 解析上一个表格的HTML和当前表格的HTML
            last_soup = BeautifulSoup(last_entry['html'], 'html.parser')
            last_table_tag = last_soup.find('table')
            
            # 获取当前表格的所有行
            current_rows = table.find_all('tr')
            
            # 尝试去除重复表头：如果续表的第一行和主表的第一行文本非常相似，则跳过续表的第一行
            # 这里做一个简单的判断：通常续表都有表头，我们默认跳过第一行(header)
            # 如果不想跳过，可以将 start_row_index 设为 0
            start_row_index = 0
            
            # 简单的表头检测：检查上一张表的最后一行和这张表的第一行
            # 或者更通用的做法：标准文档续表通常重复表头，我们假设第一行是表头并移除它
            if len(current_rows) > 0:
                # 这是一个启发式策略：如果是续表，通常第一行是重复的列名，我们跳过它
                # 只有当表格行数大于1时才跳过，防止把数据删了
                start_row_index = 1 
            
            # 将行追加到上一个表格中
            for i in range(start_row_index, len(current_rows)):
                row = current_rows[i]
                # 将行添加到上一个表格的 tbody 中（如果没有 tbody 则直接添加到 table）
                if last_table_tag.tbody:
                    last_table_tag.tbody.append(row)
                else:
                    last_table_tag.append(row)
            
            # 更新上一个表格的 HTML
            last_entry['html'] = str(last_table_tag)
            
            # --- 注脚合并逻辑 ---
            # 续表下方发现的注脚，通常属于整个大表，追加进去
            if notes:
                last_entry['notes'].extend(notes)
                
            # 注意：不修改 table_name，保持主表的名称（例如 "表3.2.1"），忽略 "续表3.2.1" 这个名字
            
        else:
            # 这是一个新表
            table_data = {
                "id": len(merged_tables) + 1,
                "table_name": table_name if table_name else "无",
                "html": str(table),
                "notes": notes
            }
            merged_tables.append(table_data)

    return merged_tables    

def extract_tables_with_section_info(html_text):
    soup = BeautifulSoup(html_text, 'html.parser')
    tables = soup.find_all('table')
    
    merged_tables = []
    
    # ==========================
    # 1. 正则表达式定义
    # ==========================
    
    # 匹配表名：支持 "表3.2.1" 或 "续表3.2.1"
    regex_table_title = re.compile(r'^\s*(?:续)?表\s*\d+(?:\.\d+)*')
    
    # 判定是否为续表
    regex_is_continuation = re.compile(r'^\s*续表')
    
    # 匹配注的开始
    regex_note_start = re.compile(r'^\s*注[：:]')
    
    # 匹配注脚内的列表项
    regex_note_item = re.compile(r'^\s*(?:[1-9]\d?|[（(]\d+[)）])[\.．、\s]')
    
    # 章节标题阻断器（用于向下找注时停止）
    regex_section_header_lookahead = re.compile(r'^\s*\d+\.\d+')
    
    # 下一个表名阻断器
    regex_next_table_caption = re.compile(r'^\s*(?:续)?表\s*\d+')

    # [新增] 匹配章节标题 (向上查找用)
    # 特征：数字开头(1, 1.1, 1.1.1) + 空白 + 中文/英文
    # 排除以"表"开头的（防止把表名当成章节）
    regex_section_title = re.compile(r'^\s*\d+(?:\.\d+)*\s+[\u4e00-\u9fa5a-zA-Z]+')

    # ==========================
    # 2. 辅助函数
    # ==========================
    
    # def clean_html_format(soup_tag):
    #     """清洗HTML，去除多余换行符，压缩体积"""
    #     html_str = str(soup_tag)
    #     # 去除标签之间的空白符（换行、缩进）
    #     html_str = re.sub(r'>\s+<', '><', html_str)
    #     return html_str.strip()

    def find_section_title(start_element):
        """从当前元素向上回溯，寻找最近的章节标题"""
        curr = start_element.previous_sibling
        # 设置最大回溯步数，防止找太远性能下降，章节标题可能离表格较远，设为100
        max_steps = 100 
        steps = 0
        
        while curr and steps < max_steps:
            # 跳过非标签元素（如纯换行符）
            if curr.name is None:
                if str(curr).strip() == "":
                    curr = curr.previous_sibling
                    continue
            
            text = curr.get_text(strip=True)
            
            # 检查是否匹配章节标题格式 (如 "3.1 一般规定")
            # 且不能是以 "表" 开头 (防止匹配到上一个表格的标题)
            # 且不能是 "注：" (防止匹配到上一个表格的注)
            if regex_section_title.match(text) and \
               not text.startswith("表") and \
               not text.startswith("续表") and \
               not text.startswith("注"):
                return text
            
            curr = curr.previous_sibling
            steps += 1
            
        return "未知章节" # 如果找了100个节点还没找到

    # ==========================
    # 3. 主循环
    # ==========================

    for idx, table in enumerate(tables):
        
        # --- 步骤 1: 向上查找表名 (范围小) ---
        table_name = None
        prev_sibling = table.previous_sibling
        steps_back = 0
        
        while prev_sibling and steps_back < 10: # 表名通常紧贴表格，10步够了
            if prev_sibling.name is None and str(prev_sibling).strip() == "":
                prev_sibling = prev_sibling.previous_sibling
                continue
            
            text = prev_sibling.get_text(strip=True)
            
            if regex_table_title.match(text):
                table_name = text
                break 
            elif text:
                break # 遇到非空且非表名的文本，停止
            
            if prev_sibling.name == 'table':
                break
            prev_sibling = prev_sibling.previous_sibling
            steps_back += 1

        # --- 步骤 2: 向下查找注 ---
        notes = []
        sibling = table.next_sibling
        in_note_section = False
        
        while sibling:
            if sibling.name is None:
                sibling = sibling.next_sibling
                continue
            
            if sibling.name in ['table', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                break
            
            if sibling.name == 'p':
                text = sibling.get_text(strip=True)
                if not text:
                    sibling = sibling.next_sibling
                    continue

                if regex_section_header_lookahead.match(text) or regex_next_table_caption.match(text):
                    break

                if regex_note_start.match(text):
                    in_note_section = True
                    notes.append(text)
                elif in_note_section:
                    if regex_note_item.match(text):
                        notes.append(text)
                    else:
                        if len(text) < 100: 
                             notes.append(text)
                        else:
                             break
                else:
                    break
            
            sibling = sibling.next_sibling

        # --- 步骤 3: 合并或新增逻辑 ---
        
        is_continuation = False
        if table_name and regex_is_continuation.match(table_name):
            is_continuation = True
        
        if is_continuation and len(merged_tables) > 0:
            # === 合并逻辑 ===
            last_entry = merged_tables[-1]
            
            # 解析HTML准备合并
            last_soup = BeautifulSoup(last_entry['html'], 'html.parser')
            last_table_tag = last_soup.find('table')
            current_rows = table.find_all('tr')
            
            # 跳过续表的表头（通常是第一行）
            start_row_index = 1 if len(current_rows) > 0 else 0
            
            for i in range(start_row_index, len(current_rows)):
                row = current_rows[i]
                if last_table_tag.tbody:
                    last_table_tag.tbody.append(row)
                else:
                    last_table_tag.append(row)
            
            # 更新 HTML（并清洗格式）
            # last_entry['html'] = clean_html_format(last_table_tag)
            
            # 合并注
            if notes:
                last_entry['notes'].extend(notes)
                
        else:
            # === 新增逻辑 ===
            
            # [关键] 只有在新表时，才去查找章节标题
            # 如果是续表，它自然属于上一个表所在的章节，不需要重复查找
            section_info = find_section_title(table)
            
            table_data = {
                "id": len(merged_tables) + 1,
                "section": section_info, # 新增字段：章节标题
                "table_name": table_name if table_name else "无",
                "html": str(table), 
                "notes": notes
            }
            if table_data['table_name']=="无":
                table_name_pattern = r"(表\s*[\d\w\.-]+\s+.*)$"
                match = re.search(table_name_pattern,table_data["section"])
                if match:
                    table_data['table_name'] = match.group(1)

            merged_tables.append(table_data)

    return merged_tables
if __name__ == '__main__':
    
    docx_file_path_str = "data/规范word_非clean/GB50015-2019建筑给水排水设计标准.docx"
    docx_file_path = Path(docx_file_path_str)
    save_path_prefix = Path(docx_file_path.parent, "parser_outputs",docx_file_path.stem)


    html_save_path = save_path_prefix.with_suffix('.html')

    html_content = convert_docx_to_html(docx_file_path_str, str(html_save_path))

    extracted_data = extract_tables_with_section_info(html_content)
    extracted_json_path = save_path_prefix.with_suffix('.json')
    json.dump(extracted_data, open(extracted_json_path, "w", encoding="utf-8"), ensure_ascii=False, indent=4)
    
    
