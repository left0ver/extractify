import streamlit as st
import requests
import time
import json

# 设置页面基本配置
st.set_page_config(
    page_title="Docx 文档处理助手",
    page_icon="📄",
    layout="centered"
)

def process_file_mock(file):
    """
    模拟接口调用的函数 (用于演示)
    """
    time.sleep(3)  # 模拟网络延迟 3秒
    return {
        "status": 200,
        "filename": file.name,
        "message": "文档解析成功",
        "data": {
            "summary": "这是一个示例文档摘要...",
            "word_count": 1250,
            "keywords": ["Streamlit", "Python", "自动化"]
        }
    }

def process_file_real(file, api_url):
    """
    真实接口调用函数
    """
    try:
        # 准备文件数据，'file' 是接口接收文件的参数名，需根据实际接口文档修改
        files = {"file": (file.name, file.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
        
        # 发起 POST 请求
        response = requests.post(api_url, files=files)
        
        # 检查响应状态
        if response.status_code == 200:
            return response.json() # 假设接口返回 JSON
        else:
            return {"error": f"接口请求失败，状态码: {response.status_code}", "details": response.text}
            
    except Exception as e:
        return {"error": f"发生异常: {str(e)}"}

def main():
    st.title("📄 Docx 文档上传与处理")
    st.markdown("上传您的 `.docx` 文档，系统将自动调用接口进行分析。")

    st.write("---")

    # 1. 文件上传组件
    uploaded_file = st.file_uploader("请选择一个文档", type=["docx"])

    if uploaded_file is not None:
        # 显示文件基本信息
        st.info(f"已加载文件: **{uploaded_file.name}** ({round(uploaded_file.size / 1024, 2)} KB)")

        # 2. 按钮触发
        if st.button("开始处理", type="primary"):
            
            # 3. Loading 状态 (Spinner)
            # 这里的文字和图标会在代码块执行期间显示
            with st.spinner('正在请求接口并解析数据，请稍候...'):
                
                # --- 切换模式 ---
                # 模式 A: 使用模拟数据 (为了让你直接看到效果)
                result = process_file_mock(uploaded_file)
                
                # 模式 B: 使用真实接口 (取消下面注释并填入你的 URL)
                # api_url = "http://your-api-endpoint.com/upload"
                # result = process_file_real(uploaded_file, api_url)
                # ----------------
            
            # 4. 展示结果
            st.success("处理完成！")
            
            st.subheader("📊 处理结果")
            
            # 美化展示 JSON 数据
            st.json(result)

            # 或者自定义展示特定字段
            if "data" in result:
                st.write("### 摘要内容:")
                st.write(result["data"].get("summary", "无摘要"))

if __name__ == "__main__":
    main()
