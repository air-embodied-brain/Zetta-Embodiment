"""Single MCP request over the same SSH bridge; optional inspection image copies."""
import argparse,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]

def request(method,params,scope='agent'):
    p=subprocess.Popen([sys.executable,'-B',str(ROOT/'harness/rax.py'),'mcp','--scope',scope],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace')
    def receive():
        line=p.stdout.readline()
        if not line:
            p.wait(timeout=30)
            detail=p.stderr.read()
            raise RuntimeError('SSH MCP bridge closed before a response: '+detail)
        return json.loads(line)
    try:
        p.stdin.write(json.dumps({'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-06-18','capabilities':{},'clientInfo':{'name':'local-ssh-tools','version':'1'}}})+'\n');p.stdin.flush()
        first=receive()
        if 'error' in first:raise RuntimeError(first)
        p.stdin.write(json.dumps({'jsonrpc':'2.0','id':2,'method':method,'params':params})+'\n');p.stdin.flush()
        response=receive()
        if 'error' in response:raise RuntimeError(response)
        return response['result']
    finally:
        p.stdin.close();p.wait(timeout=30)

def call(name,args):return request('tools/call',{'name':name,'arguments':args})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scope',choices=['agent','assistance'],default='agent');ap.add_argument('tool');ap.add_argument('arguments',nargs='?',default='{}');ap.add_argument('--images',help='New directory relative to inspection/ for selected image copies')
    a=ap.parse_args()
    result=request('tools/list',{},a.scope) if a.tool=='list' else request('tools/call',{'name':a.tool,'arguments':json.loads(a.arguments)},a.scope)
    if a.tool=='list':print(json.dumps(result,ensure_ascii=True,indent=2));return
    folder=None
    if a.images:
        folder=(ROOT/'inspection'/a.images).resolve()
        if not folder.is_relative_to(ROOT/'inspection'):raise ValueError('Inspection path escapes project')
        folder.mkdir(parents=True,exist_ok=False)
    count=0
    for block in result.get('content',[]):
        if block['type']=='text':print(block['text'])
        elif block['type']=='image':
            count+=1
            if folder:
                import base64
                path=folder/f'image-{count}.png';path.write_bytes(base64.b64decode(block['data']));print('Inspection image:',path)
    if folder:(folder/'reply.json').write_text(json.dumps({**result,'content':[b for b in result['content'] if b['type']!='image']},indent=2),encoding='utf-8')
    print('Image blocks:',count)
    if result.get('isError'):raise SystemExit(1)
if __name__=='__main__':main()
