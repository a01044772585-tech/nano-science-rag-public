"""Shared local formula rendering for every human-facing HTML view."""
SCRIPTS = r'''<script>
window.MathJax={startup:{typeset:false},loader:{load:[]},tex:{packages:['base','ams'],maxBuffer:20000},svg:{fontCache:'local'}};
</script><script defer src="/static/science/tex-svg-full.js"></script>
<script defer src="/static/science/readable-science.js?v=3.2.11"></script>
<style>mjx-container{max-width:100%;overflow-x:auto;overflow-y:hidden} [data-science-rendered]{white-space:normal}</style>'''


def readable_html(source):
    return source.replace('</head>', SCRIPTS + '</head>')
