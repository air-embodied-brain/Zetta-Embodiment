from pathlib import Path
from aiohttp import web

site = Path(__file__).resolve().parent / "site"

async def page(request):
    return web.FileResponse(site / "index.html")

async def manifest(request):
    return web.FileResponse(site / "review.json")

app = web.Application()
app.router.add_get("/", page)
app.router.add_get("/review.json", manifest)
app.router.add_static("/clips/", site / "clips")
v02 = site / "earphone-v02-h20"

async def v02_page(request):
    return web.FileResponse(v02 / "index.html")

async def v02_manifest(request):
    return web.FileResponse(v02 / "review.json")

app.router.add_get("/earphone-v02-h20/", v02_page)
app.router.add_get("/earphone-v02-h20/review.json", v02_manifest)
app.router.add_static("/earphone-v02-h20/clips/", v02 / "clips")
y01 = site / "earphone-y01-h20"

async def y01_page(request):
    return web.FileResponse(y01 / "index.html")

async def y01_manifest(request):
    return web.FileResponse(y01 / "review.json")

app.router.add_get("/earphone-y01-h20/", y01_page)
app.router.add_get("/earphone-y01-h20/review.json", y01_manifest)
app.router.add_static("/earphone-y01-h20/clips/", y01 / "clips")
y02 = site / "earphone-y02-h20"

async def y02_page(request):
    return web.FileResponse(y02 / "index.html")

async def y02_manifest(request):
    return web.FileResponse(y02 / "review.json")

app.router.add_get("/earphone-y02-h20/", y02_page)
app.router.add_get("/earphone-y02-h20/review.json", y02_manifest)
app.router.add_static("/earphone-y02-h20/clips/", y02 / "clips")
y04 = site / "earphone-y04-h20"

async def y04_page(request):
    return web.FileResponse(y04 / "index.html")

async def y04_manifest(request):
    return web.FileResponse(y04 / "review.json")

app.router.add_get("/earphone-y04-h20/", y04_page)
app.router.add_get("/earphone-y04-h20/review.json", y04_manifest)
app.router.add_static("/earphone-y04-h20/clips/", y04 / "clips")
web.run_app(app, host="127.0.0.1", port=19843, access_log=None)
