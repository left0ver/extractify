import json
import socket

import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from websockets.sync.client import connect

# 创建一个 Session
s = requests.Session()


class KeepAliveAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        # socket_options 是 urllib3 传递给 socket 的参数
        socket_options = socket.getdefaulttimeout()

        # 定义 TCP Keep-Alive 选项
        # 不同操作系统常量可能不同，这里以 Linux/Mac 为例
        # Windows 上可能需要使用 socket.IOCTL_SIO_KEEPALIVE_VALS
        options = [
            (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
            (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60),  # 60秒无数据就开始探测
            (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10),  # 探测间隔10秒
            (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5),  # 探测失败5次后断开
        ]

        pool_kwargs["socket_options"] = options
        super(KeepAliveAdapter, self).init_poolmanager(
            connections, maxsize, block, **pool_kwargs
        )


# 设置页面基本配置
st.set_page_config(page_title="Docx 文档处理助手", page_icon="📄", layout="centered")


def process_file(file):
    """
    模拟接口调用的函数 (用于演示)
    """
    # time.sleep(3)  # 模拟网络延迟 3秒
    # return {
    #     "status": 200,
    #     "filename": file.name,
    #     "message": "文档解析成功",
    #     "data": {
    #         "summary": "这是一个示例文档摘要...",
    #         "word_count": 1250,
    #         "keywords": ["Streamlit", "Python", "自动化"]
    #     }
    # }

    try:
        # 发起请求
        response = s.get(
            "http://10.23.48.124:8000/api/analyze/full_process", timeout=(10, 2400)
        )

    except Exception as e:
        print(f"请求失败: {e}")


def process_file_real(file, api_url):
    """
    真实接口调用函数
    """
    try:
        files = {
            "file": (
                file.name,
                file.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        }
        try:
            # 发起请求
            response = requests.post(
                "http://10.23.48.124:8000/api/analyze/upload", files=files
            )
            task_id = response.json().get("task_id")
            print(f"上传成功，任务ID: {task_id}")
            print(response)
            web_socket_url = f"ws://10.23.48.124:8000/ws/analyze/{task_id}"

            # 通过 WebSocket 获取处理结果
            # ws = websockets.connect(web_socket_url)
            st.subheader("📊 处理结果")
            with connect(web_socket_url) as ws:
                while True:
                    try:
                        message = ws.recv()
                        message = json.loads(message)
                        if message["type"] == "log":
                            st.write(message["message"])
                        elif message["type"] == "process_log":
                            st.markdown(f"&emsp;&emsp;{message['message']}")
                        print(f"收到消息: {message}")
                        
                        if message.get("data") is not None:
                            st.json(message["data"]["inspection_results"])
                            st.success("处理完成!")
                            break  
                    except Exception as e:
                        st.error(f"接收消息失败: {e}")
                        break

        except Exception as e:
            print(f"请求失败: {e}")

        if response.status_code == 200:
            return response.json()  # 假设接口返回 JSON
        else:
            return {
                "error": f"接口请求失败，状态码: {response.status_code}",
                "details": response.text,
            }

    except Exception as e:
        return {"error": f"发生异常: {str(e)}"}


def main():
    st.title("📄 消防查验报告上传与处理")
    st.markdown("上传您的查验报告，必须是`.docx`文件 ，系统将自动调用接口进行分析。")

    st.write("---")

    # 1. 文件上传组件
    uploaded_file = st.file_uploader("请选择一个文档", type=["docx"])

    if uploaded_file is not None:
        # 显示文件基本信息
        st.info(
            f"已加载文件: **{uploaded_file.name}** ({round(uploaded_file.size / 1024, 2)} KB)"
        )

        # 2. 按钮触发
        if st.button("开始处理", type="primary"):
            # 3. Loading 状态 (Spinner)
            # 这里的文字和图标会在代码块执行期间显示
            with st.spinner("正在请求接口并解析数据，请稍候..."):
                # --- 切换模式 ---
                # 模式 A: 使用模拟数据 (为了让你直接看到效果)
                # result = process_file_mock(uploaded_file)

                # 模式 B: 使用真实接口 (取消下面注释并填入你的 URL)
                api_url = "http://10.23.48.124:8000/api/analyze/full_process"
                result = process_file_real(uploaded_file, api_url)

            

            # st.json(result)
            # if "data" in result:
            #     st.write("### 摘要内容:")
            #     st.write(result["data"].get("summary", "无摘要"))


if __name__ == "__main__":
    main()
