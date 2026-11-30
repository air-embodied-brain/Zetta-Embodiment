"""Start the local API; bind publicly only with explicit authentication."""
import argparse
import os

def main():
    import uvicorn
    from .api import create_app
    parser=argparse.ArgumentParser()
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8787)
    parser.add_argument("--root",default=None)
    args=parser.parse_args()
    if args.host not in {"127.0.0.1","localhost","::1"} and not os.environ.get("ASTRA_SERVICE_TOKEN"):
        parser.error("Set ASTRA_SERVICE_TOKEN before binding to a non-loopback address")
    uvicorn.run(create_app(args.root),host=args.host,port=args.port)
if __name__=="__main__":main()
