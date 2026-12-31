import os
from types import SimpleNamespace
from openai import OpenAI
from dotenv import load_dotenv
from Tools import TOOLS


load_dotenv()

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)
stream=client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[
        {
            "role":"user",
            "content":"Tell me the weather of Pune and weather of delhi."
        }
    ],
    tools=TOOLS,
    stream=True
)

calls={}
for chunk in stream:
    if not chunk.choices[0].delta:
        continue
    
    delta=chunk.choices[0].delta
    for tc in (delta.tool_calls or []):
        obj=calls.setdefault(
            tc.index,
            SimpleNamespace(
                id=None,
                function=SimpleNamespace(
                    name="",
                    arguments=""
                )
            )
        )
        
        #Alternate way to do the same thing
        '''if tc.index not in calls:
            calls[tc.index]={
                "id":None,
                "name":"",
                "arguments":""
            }'''
        
        obj=calls[tc.index]
        if tc.id:
            obj.id=tc.id
        if tc.function and tc.function.name:
            obj.function.name+=tc.function.name
        if tc.function and tc.function.arguments:
            obj.function.arguments+=tc.function.arguments

    callslist=[]
    for key in sorted(calls):
        callslist.append(calls[key])