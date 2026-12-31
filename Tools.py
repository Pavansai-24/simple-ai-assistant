from datetime import datetime
from logging import log
import requests
import qrcode
import json

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url=f"https://wttr.in/{city}?format=3"
    response=requests.get(url,timeout=10)
    response.raise_for_status()
    return response.text

def generate_qr_code(text):
    qr=qrcode.make(text)
    qr.save("generated_qr_code.png")
    return {
        "status": "success",
        "message": "QR code generated successfully",
        "file": "generated_qr_code.png"
    }

def get_user_city():
    city=input("Enter your city name:")
    return city

#TOOLS=[{},{}]
TOOLS=[
    {
        "type":"function",
        "function":{
            "name":"get_current_time",
            "description":"Get the current date and time in the format YYYY-MM-DD HH:MM:SS",
            "parameters":{
                "type":"object",
                "properties":{},
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"get_city_weather",
            "description":"returns the current weather for a given city",
            "parameters":{
                "type":"object",
                "properties":{
                    "city":{
                        "type":"string",
                        "description":"The name of the city to get the weather for",

                    }
                },
                "required":["city"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"generate_qr_code",
            "description":"Generates a QR code for the given text and saves it as an image file.",
            "parameters":{
                "type":"object",
                "properties":{
                    "text":{
                        "type":"string",
                        "description":"The text to encode in the QR code."
                    }
                },
                "required":["text"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"get_user_city",
            "description":"Prompts the user to enter their city name and returns it.",
            "parameters":{
                "type":"object",
                "properties":{}
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP={
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "generate_qr_code": generate_qr_code,
    "get_user_city": get_user_city
}

def run_tool(tool_call):
    func_name=tool_call.function.name
    func_args={}
    try:
        func_args=json.loads(tool_call.function.arguments)
        log(f"@ {func_name}({func_args})")
        fn=FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result=fn(**func_args)
    except Exception as e:
        result=f"Error executing tool '{func_name}': {str(e)}"
            
    log(f"  --> Result: {result}")
    return str(result)
    
    

