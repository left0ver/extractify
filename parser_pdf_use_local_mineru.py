# import os
# import time
# import zipfile

# import requests


# url = "http://localhost:8002/file_parse"
# data = {
#     "files": [
#     "202412143002159_张文超_培养计划.pdf"
#     ],
#     "output_dir":"111",
#     "backend": "vlm-transformers",
#     "parse_method": "auto",
#     "return_md":True,
#     "return_middle_json":True,
#     "return_model_output":True,
#     "return_content_list":True,
#     "return_images":False,
#     "response_format_zip":True,
#     "start_page_id":0,
#     "end_page_id":99999,
#   }

# response = requests.post(url, data=data)
# if response.status_code == 200:
#     result = response.json()
#     print("response success. result:{}".format(result))


import requests
import os
import zipfile
from zipfile import ZipFile

url = "http://localhost:8002/file_parse"


need_parse_files = [
    "202412143002159_张文超_培养计划.pdf",
    "202412143002159_张文超_培养计划1.pdf",
]

# 3. 构造普通表单字段 (对应 curl 中的 -F key=value)
# 注意：虽然 python 有 True/False，但为了确保与 curl 行为一致，建议使用字符串 'true'/'false'
payload = {
    "output_dir": "./output111",
    "lang_list": ["ch"],
    # 'backend': 'vlm-transformers',
    "backend": "vlm-http-client",
    "parse_method": "auto",
    "formula_enable": True,
    "table_enable": True,
    "server_url": "http://mineru-openai-server:30000",
    "return_md": True,
    "return_middle_json": True,
    "return_model_output": True,
    "return_content_list": True,
    "return_images": False,
    "response_format_zip": True,
    "end_page_id": 99999,
    "start_page_id": 0,
}

# files = {
#     'files': (os.path.basename(file_path), open(file_path, 'rb'), 'application/pdf')
# }

# files = {
#     'files': [(os.path.basename(file_path), open(file_path, 'rb'), 'application/pdf') for file_path in need_parse_files],
# }
files = [
    {"files": (os.path.basename(file_path), open(file_path, "rb"), "application/pdf")}
    for file_path in need_parse_files
]

for file in files:
    try:
        print(f"正在上传并解析: {file['files'][0]} ...")
        response = requests.post(url, data=payload, files=file)

        if response.status_code == 200:
            print("请求成功！")
            # output_filename = "parse_result.zip"
            output_filename = f"{file['files'][0]}.zip"
            with open(output_filename, "wb") as f:
                f.write(response.content)

            print(f"解析结果已保存为: {output_filename}")
            
            with zipfile.ZipFile(output_filename, "r") as f:
                f.extractall("./")
                print(f"解析结果已解压到: {file['files'][0]}")
            os.remove(output_filename)

        else:
            print(f"请求失败，状态码: {response.status_code}")
            print("错误信息:", response.text)

    except Exception as e:
        print(f"发生异常: {e}")
    finally:
        # 关闭文件句柄
        file["files"][1].close()
