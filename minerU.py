import os
import time
import zipfile
import glob
import requests

import pymupdf
token = "eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI3MjAwODc2MyIsInJvbCI6IlJPTEVfUkVHSVNURVIiLCJpc3MiOiJPcGVuWExhYiIsImlhdCI6MTc2NTc5MjU1MCwiY2xpZW50SWQiOiJsa3pkeDU3bnZ5MjJqa3BxOXgydyIsInBob25lIjoiMTgyMTQ5ODk3NjkiLCJvcGVuSWQiOm51bGwsInV1aWQiOiJiZDY2NWFhNS1lN2I1LTQyYWQtOGViYS0yODhjNjJlMTU1NTAiLCJlbWFpbCI6IiIsImV4cCI6MTc2NzAwMjE1MH0.6uA7mlf2vrIzS2tKuk6nV3eTUswrZgOQrjgLkYpFSJgBJ1ziGwL99Yl3lz3YRvfFA6tdk3ghhOsZdrhqGqXhNw"

url = "https://mineru.net/api/v4/file-urls/batch"
header = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
# filename = "data/规范pdf_非clean/GB50015-2019建筑给水排水设计标准-458-478.pdf"
pdf_dir ="data/规范pdf_非clean/"
parser_dir = "data/规范pdf_非clean/minerU_parser_outputs1"

pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))
unprocessed_pdf_files = [pdf_file for pdf_file in pdf_files if not os.path.exists(os.path.join(parser_dir, f"{os.path.basename(pdf_file).split('.')[0]}"))]
# filenames = [
#     "data/规范pdf_非clean/GB 50151-2010 泡沫灭火系统设计规范.pdf",
#     "data/规范pdf_非clean/GB 50222-2017 建筑内部装修设计防火规范.pdf",
#     "data/规范pdf_非clean/GB 50263-2007 气体灭火系统施工及验收规范(附条文说明).pdf",
#     "data/规范pdf_非clean/GB 50300-2013建筑工程施工质量验收统一标准.pdf",
#     "data/规范pdf_非clean/GB 50370-2005 气体灭火系统设计规范.pdf",
#     "data/规范pdf_非clean/GB50015-2019建筑给水排水设计标准.pdf",
# ]
# unprocessed_pdf_files =["data/规范pdf_非clean/GB 50015-2019 建筑给水排水设计标准.pdf"]

for filename in unprocessed_pdf_files:
    doc = pymupdf.open(filename)
    num_pages = doc.page_count
    print(f"{filename} has {num_pages} pages.")
    
data = {
    # "files": [
    #     {
    #         "name": filename,
    #         "data_id": "abcd",
    #         # "page_ranges": "458-465",
    #     }
    # ],
    "files": [
        {
            "name": filename,
            "data_id": "abcd",
        }
        for filename in unprocessed_pdf_files
    ],
    "model_version": "vlm",
    "extra_formats": ["html", "docx", "latex"],
}

file_path = unprocessed_pdf_files
batch_id = None
try:
    response = requests.post(url, headers=header, json=data)
    if response.status_code == 200:
        result = response.json()
        print("response success. result:{}".format(result))
        if result["code"] == 0:
            batch_id = result["data"]["batch_id"]
            urls = result["data"]["file_urls"]
            print("batch_id:{},urls:{}".format(batch_id, urls))
            for i in range(0, len(urls)):
                with open(file_path[i], "rb") as f:
                    res_upload = requests.put(urls[i], data=f)
                    if res_upload.status_code == 200:
                        print(f"{urls[i]} upload success")
                    else:
                        print(f"{urls[i]} upload failed")
        else:
            print("apply upload url failed,reason:{}".format(result.msg))
    else:
        print(
            "response not success. status:{} ,result:{}".format(
                response.status_code, response
            )
        )
except Exception as err:
    print(err)


print("*" * 100)
url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
header = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}


def all_completed(status_list):
    for status in status_list:
        if not status:
            return False
    return True


is_completed = [False] * len(pdf_files)

while not all_completed(is_completed):
    time.sleep(60)  # 等待一段时间，确保文件处理完成
    res = requests.get(url, headers=header)
    # print(res.status_code)
    # print(res.json())
    extract_results = res.json()["data"]["extract_result"]
    for i, res in enumerate(extract_results):
        if res["state"] == "done" and not is_completed[i]:
            is_completed[i] = True
            origin_filename = res["file_name"]
            save_path = os.path.join(
                "data/规范pdf_非clean/parser_outputs",
                f"{os.path.basename(origin_filename).split('.')[0]}.zip",
            )
            if os.path.exists(save_path.split(".")[0]):
                print(f"文件 {save_path} 已存在，跳过下载。")
                continue
            print(f"download_url: {res['full_zip_url']}")
            # 下载解析后的文件并保存到本地
            download_url = res["full_zip_url"]
            response = requests.get(download_url)
            with open(save_path, "wb") as f:
                f.write(response.content)
            # print("文件已下载并保存为 extracted_files.zip")
            with zipfile.ZipFile(save_path, "r") as zip_ref:
                zip_ref.extractall(save_path.split(".")[0])
            print(f"文件已解压到 {save_path.split('.')[0]}")
            # 删除对应的zip文件
            os.remove(save_path)
