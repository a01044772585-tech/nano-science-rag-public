/* Presentation only: original API evidence, offsets and embeddings stay intact. */
(() => {
  const pattern = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|<(sup|sub)>([^<>]+)<\/\5>/g;
  let busy = false, queued = false, timer;
  async function render() {
    if (busy) { queued = true; return; }
    busy = true;
    try {
      await MathJax.startup.promise;
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      const nodes = [];
      while (walker.nextNode()) {
        const node = walker.currentNode;
        if (!node.parentElement || node.parentElement.closest('script,style,textarea,input,select,option,code,[data-science-rendered],mjx-container')) continue;
        pattern.lastIndex = 0;
        if (pattern.test(node.data)) nodes.push(node);
      }
      for (const node of nodes) {
        if (!node.isConnected) continue;
        const source = node.data, fragment = document.createDocumentFragment();
        let cursor = 0;
        pattern.lastIndex = 0;
        const matches = [...source.matchAll(pattern)];
        for (const match of matches) {
          fragment.append(document.createTextNode(source.slice(cursor, match.index)));
          const span = document.createElement('span');
          span.dataset.scienceRendered = 'true';
          span.title = '原始公式：' + match[0];
          if (match[5]) {
            const element = document.createElement(match[5]);
            element.textContent = match[6];
            span.append(element);
            fragment.append(span);
            cursor = match.index + match[0].length;
            continue;
          }
          // MinerU emits escaped spacing tildes in math. Do not touch \tilde.
          const tex = (match[1] ?? match[2] ?? match[3] ?? match[4]).replace(/\\~(?=\s|[A-Za-z])/g, '~');
          try {
            const svg = await MathJax.tex2svgPromise(tex, {display: match[1] !== undefined || match[4] !== undefined});
            if (svg.querySelector('[data-mml-node="merror"]')) throw new Error('Unrecognized TeX');
            span.append(svg);
          } catch (_) {
            span.textContent = match[0];
            span.title = '该公式需核对原文；为防止误改，保留原始标记。';
          }
          fragment.append(span);
          cursor = match.index + match[0].length;
        }
        fragment.append(document.createTextNode(source.slice(cursor)));
        node.replaceWith(fragment);
      }
    } finally {
      busy = false;
      if (queued) { queued = false; schedule(); }
    }
  }
  function schedule() { clearTimeout(timer); timer = setTimeout(render, 100); }
  new MutationObserver(schedule).observe(document.body, {childList:true,subtree:true,characterData:true});
  schedule();
})();
