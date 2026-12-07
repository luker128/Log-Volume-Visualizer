#! /bin/env python3
import re
import sys
import os

file_path = os.path.dirname(__file__) + "/"
with open(file_path + "index.html") as html:
    html_template = html.readlines()

with open(file_path + "style.css") as css:
    style_content = css.read()

with open(file_path + "script.js") as js:
    script_content = js.read()

with open(sys.argv[1]) as csv:
    embedded_content = csv.readlines()

for line in html_template:
    if "script.js" in line:
        print("<script type='text/javascript'>")
        print(script_content)
        print("</script>")
    elif "style.css" in line:
        print("<style>")
        print(style_content)
        print("</style>")
    elif "embeddedFile" in line:
        print("<script type='text/javascript'> embeddedFile=\"", end="")
        for emb_line in embedded_content:
            print("{}\\n".format(emb_line[:-1]), end="")
        print("\";</script>")
    else:
        print(line, end='')
