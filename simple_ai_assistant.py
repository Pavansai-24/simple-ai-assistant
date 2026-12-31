#standard library imports
import os

#Third party imports
from openai import OpenAI
from dotenv import load_dotenv

#local imports
from Tools import TOOLS, run_tool
from Utilities.utilities import log

load_dotenv()

print("Base URL:", os.getenv("BASE_URL"))
print("Model:", os.getenv("MODEL"))
print("API Key:", os.getenv("API_KEY"))

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages=[]

MAX_STEPS=5

messages.append(
    {
        "role":"system",
        "content":"You are a helpful AI assistant. Answer general questions using your knowledge. Use tools only when required for the user's request. Keep answers simple, clear and under 100 words."
    }
)

def stream_chat(history):
    stream=client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        tools=TOOLS,
        stream=True
    )

    full_response=""
    calls={}
    label_printed=False
    try:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta=chunk.choices[0].delta

            #1.content streaming
            if delta.content:
                if not label_printed:
                    print("@Assistant: ",end="",flush=True)
                    label_printed=True
                print(delta.content,end="",flush=True)
                full_response+=delta.content

            #2.Tool calls
            for tc in (delta.tool_calls or []):
                if tc.index not in calls:
                    calls[tc.index]={
                        "id":None,
                        "name":"",
                        "arguments":""
                    }

                obj=calls[tc.index]
                if tc.id:
                    obj["id"]=tc.id
                if tc.function and tc.function.name:
                    obj["name"]+=tc.function.name
                if tc.function and tc.function.arguments:
                    obj["arguments"]+=tc.function.arguments
    except KeyboardInterrupt:
        print("\n {stopped by you}")
        calls={}

    if label_printed:
        print()

    callslist=[]
    for key in sorted(calls):
        callslist.append(calls[key])


    return full_response,callslist


def build_tool_calls_payload(tool_calls):
    payload=[]
    for tool_call in tool_calls:
        tool_call_dict={
            "id":tool_call["id"],
            "type":"function",
            "function":{
                "name":tool_call["name"],
                "arguments":tool_call["arguments"]
            }
        }
        payload.append(tool_call_dict)
    return payload

#chat loop starts here
while True:

    user_input=input("\nsai:")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("Exiting the assistant. Goodbye!")
        break

    messages.append(
        {
            "role":"user",
            "content":user_input

        }
    )
    '''response = client.chat.completions.create(

        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS
    )
    msg=response.choices[0].message'''


    #chained tool calling
    for step in range(MAX_STEPS):
        full_respose,tool_calls=stream_chat(messages)
        #msg=response.choices[0].message

        if not tool_calls:
            break

        log(f"step {step+1}: model requested {len(tool_calls)} tool calls")

        messages.append(
            {
                "role":"assistant",
                "content":full_respose,
                "tool_calls":build_tool_calls_payload(tool_calls)
            }
        )

        for tool_call in tool_calls:
            result=run_tool(tool_call)
            messages.append(
                {
                    "role":"tool",
                    "tool_call_id":tool_call.id,
                    "content":str(result)
                }
            )
    else:
        fallback="Maximum steps reached without a final response. Please try again."
        messages.append(
            {
                "role":"assistant",
                "content":fallback
            }
        )
        print("Assistant:"+fallback)
        continue

        #2nd call to the model after tool execution
        '''response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS
        )
        msg=response.choices[0].message'''
        