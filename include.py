# %% cerebras ai 大模型调用
# import os
# from cerebras.cloud.sdk import Cerebras
#
# client = Cerebras(
#     # This is the default and can be omitted
#     api_key=os.environ.get("CEREBRAS_API_KEY")
# )

# stream = client.chat.completions.create(
#     messages=[
#         {
#             "role": "system",
#             "content": ""
#         }
#     ],
#     model="llama-4-scout-17b-16e-instruct",
#     # stream=True,
#     stream=False,
#     max_completion_tokens=2048,
#     temperature=0.2,
#     top_p=1
# )
#
# # for chunk in stream:
# #   print(chunk.choices[0].delta.content or "", end="")
import os
import dotenv

# from utils import remove_think_response

dotenv.load_dotenv()
from cerebras.cloud.sdk import Cerebras
from typing import Optional, Dict, Any


def call_cerebras_model(
        prompt: str,
        max_context_length: int = 8192,  # 支持最大8192 token
        model_name: str = "llama-4-scout-17b-16e-instruct",
        temperature: float = 0.2,
        top_p: float = 1.0,
        max_completion_tokens: int = 2048
) -> Dict[str, Any]:
    """
    调用Cerebras模型并返回结果

    Args:
        prompt: 输入提示词
        max_context_length: 最大上下文长度
        model_name: 模型名称
        temperature: 控制生成多样性
        top_p: 核采样参数
        max_completion_tokens: 最大生成token数

    Returns:
        dict: 包含状态和结果的字典
    """
    try:
        # 确保提示词不超过最大上下文长度
        if len(prompt) > max_context_length:
            prompt = prompt[-max_context_length:]

        client = Cerebras(
            api_key=os.environ.get("CEREBRAS_API_KEY")
        )

        response = client.chat.completions.create(
            messages=[{
                "role": "user",
                "content": prompt
            }],
            model=model_name,
            stream=False,
            # max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            top_p=top_p,
            # stop=None
        )

        if response.choices and len(response.choices) > 0:
            return {
                "status": "success",
                "content": response.choices[0].message.content,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
        else:
            return {
                "status": "error",
                "message": "无返回结果"
            }

    except Exception as e:
        return {
            "status": "exception",
            "message": str(e)
        }


# print(call_cerebras_model("软件测试"))
# print(call_cerebras_model("软件测试").get('content', '无'))
# %% 算力云api
import requests
import json


def call_suanli_api(message: str, model: str = "free:QwQ-32B") -> dict:
    """
    调用算力科技API

    Args:
        message: 用户输入的消息
        model: 使用的模型名称

    Returns:
        dict: API返回结果
    """
    url = "https://api.suanli.cn/v1/chat/completions"

    headers = {
        "Authorization": "Bearer sk-W0rpStc95T7JVYVwDYc29IyirjtpPPby6SozFMQr17m8KWeo",
        "Content-Type": "application/json"
    }

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": message
            }
        ]
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(data))
        response.raise_for_status()  # 如果响应状态码不是200，将抛出异常
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


# # 使用示例
# if __name__ == "__main__":
#     user_message = "如何看待人的一生"
#     result = call_suanli_api(user_message)
#
#     if "error" in result:
#         print(f"调用失败: {result['error']}")
#     else:
#         print("API返回结果:")
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#
#         # 提取并打印回答内容
#         if "choices" in result and len(result["choices"]) > 0:
#             content = result["choices"][0]["message"]["content"]
#             content = remove_think_response(content)
#             print("\n模型回复:")
#             print(content)
#         else:
#             print("未找到模型回复内容")

# %% cloudflare
import requests
import json


def call_cloudflare_ai_api(account_id: str, api_token: str, message: str,
                           model: str = "@cf/meta/llama-3.1-8b-instruct") -> dict:
    """
    调用Cloudflare AI API

    Args:
        account_id: Cloudflare账户ID
        api_token: API令牌
        message: 用户输入的消息
        model: 使用的模型

    Returns:
        dict: API返回结果
    """
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": message
            }
        ]
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(data))
        response.raise_for_status()  # 如果响应状态码不是200，将抛出异常
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


# 使用示例
# if __name__ == "__main__":
#     # 请替换为您的实际账户ID和API令牌
#     ACCOUNT_ID = "your_account_id_here"
#     API_TOKEN = "your_api_token_here"
#
#     user_message = "how to build a wooden spoon in 3 short steps? give as short as answer as possible"
#
#     print("调用Cloudflare AI API...")
#     result = call_cloudflare_ai_api(ACCOUNT_ID, API_TOKEN, user_message)
#
#     if "error" in result:
#         print(f"调用失败: {result['error']}")
#     else:
#         print("API返回结果:")
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#
#         # 提取并打印回答内容
#         if "choices" in result and len(result["choices"]) > 0:
#             content = result["choices"][0]["message"]["content"]
#             print("\n模型回复:")
#             print(content)
#         else:
#             print("未找到模型回复内容")
# %% groq api

from groq import Groq
from typing import Generator, Optional, Dict, Any


def call_groq_api(
        content: str,
        model: str = "gemma2-9b-it",
        temperature: float = 1.0,
        max_completion_tokens: int = 1024,
        top_p: float = 1.0,
        stream: bool = False,
        stop: Optional[list] = None
) -> Dict[str, Any]:
    """
    调用Groq API并返回流式响应

    Args:
        content: 用户输入内容
        model: 使用的模型
        temperature: 温度参数
        max_completion_tokens: 最大生成token数
        top_p: 核采样参数
        stream: 是否流式传输
        stop: 停止标记列表

    Returns:
        Generator[str, None, None]: 流式返回结果
    """
    client = Groq()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": content
            }],
            temperature=temperature,
            # max_completion_tokens=max_completion_tokens,
            top_p=top_p,
            stream=stream,
            stop=stop
        )

        if response.choices and len(response.choices) > 0:
            return {
                "status": "success",
                "content": response.choices[0].message.content,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
        else:
            return {
                "status": "error",
                "message": "无返回结果"
            }

    except Exception as e:
        return {
            "status": "exception",
            "message": str(e)
        }

    # print(call_groq_api("毛泽东").get('content'))


# %% 调用谷歌api
import google.generativeai as genai
from typing import Optional

google_apikey = os.environ.get("GOOGLE_API_KEY")


class GeminiClient:
    def __init__(self, api_key: str = google_apikey, model_name: str = "gemini-2.5-flash", transport: str = "rest"):
        """
        初始化 Gemini 客户端

        :param api_key: Google API 密钥
        :param model_name: 使用的模型名称，默认为 gemini-2.5-flash
        :param transport: 传输协议，默认使用 'rest'
        """
        if not api_key:
            raise ValueError("API key 不能为空")
        self.api_key = api_key
        self.model_name = model_name
        self.transport = transport
        genai.configure(api_key=self.api_key, transport=self.transport)
        self.model = genai.GenerativeModel(self.model_name)

    def generate_text(self, prompt: str, max_retries: int = 3, timeout: int = 60) -> Optional[str]:
        """
        生成文本响应

        :param prompt: 用户输入提示词
        :param max_retries: 最大重试次数
        :param timeout: 请求超时时间（秒）
        :return: 生成的完整文本或 None（失败时）
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt 不能为空")

        retries = 0
        while retries < max_retries:
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(max_output_tokens=8192),
                    request_options={"timeout": timeout}
                )
                return response.text  # 返回完整文本
            except Exception as e:
                print(f"[尝试 {retries + 1}/{max_retries}] 调用 Gemini 失败: {str(e)}")
                retries += 1
        return None

# if __name__ == '__main__':
#     apikey = "AIzaSyAMWDS_x8CO7Era9s4FojMri9L-xXkT43U"
#     text = "中国土地改革"
#
#     client = GeminiClient(apikey)
#     result = client.generate_text(text)
#
#     if result:
#         print("完整生成结果：\n", result)
#     else:
#         print("调用失败或未收到有效响应。")
