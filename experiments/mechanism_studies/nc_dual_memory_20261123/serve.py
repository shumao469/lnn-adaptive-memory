"""Read-only local pilot monitor."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        endpoint=self.path.partition("?")[0]
        try:
            state=json.loads((ROOT/"progress.json").read_bytes())
        except (OSError,ValueError):
            state={"status":"waiting_for_worker"}
        if endpoint=="/status.json":
            body=json.dumps(state,ensure_ascii=False,indent=2).encode("utf-8")
            mime="application/json; charset=utf-8"
        elif endpoint in ("/","/index.html"):
            body=('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="3">'
                  '<title>NC 双时间尺度记忆</title><style>body{background:#111b24;color:#e4edf4;margin:30px;font:16px/1.7 system-ui}pre{white-space:pre-wrap}</style>'
                  '<h1>双积分器双时间尺度记忆试验</h1><pre>'
                  +html.escape(json.dumps(state,ensure_ascii=False,indent=2))+'</pre>').encode("utf-8")
            mime="text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self,*args):
        pass


if __name__=="__main__":
    ThreadingHTTPServer(("127.0.0.1",8798),Handler).serve_forever()
