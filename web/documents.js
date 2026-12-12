/* 文档管理面板：只提供“更新资料”一个操作，并跟踪后台更新任务。
 * PDF 的新增、替换、删除都由用户直接在 data/raw_pdfs 文件夹中完成；
 * 点击“更新资料”后，库按文件夹中的实际 PDF 做新增 / 更新 / 移除。 */
(function () {
  'use strict';
  var BASE = '/api/v1/admin/documents';
  var TOKEN_KEY = 'rag_admin_token';

  var toggle = document.getElementById('docs-toggle');
  var panel = document.getElementById('docs-panel');
  var closeBtn = document.getElementById('docs-close');
  var tokenRow = document.getElementById('docs-token-row');
  var tokenInput = document.getElementById('docs-token');
  var tokenSave = document.getElementById('docs-token-save');
  var syncBtn = document.getElementById('docs-sync');
  var reloadBtn = document.getElementById('docs-reload');
  var statusEl = document.getElementById('docs-status');
  var logEl = document.getElementById('docs-log');
  var rowsEl = document.getElementById('docs-rows');
  var warnEl = document.getElementById('docs-warnings');
  var footEl = document.getElementById('docs-foot');

  var isOpen = false;
  var lastRows = [];     // 最近一次文档列表，用于更新前提示
  var timer = null;      // 轮询任务的定时器
  var followed = null;   // 正在跟踪的任务 id

  // ---------------- 请求 ----------------
  function headers(extra) {
    var h = extra || {};
    var token = localStorage.getItem(TOKEN_KEY) || '';
    if (token) h['X-Admin-Token'] = token;
    return h;
  }

  function detailOf(body) {
    if (!body) return '';
    return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body);
  }

  async function api(path, opts) {
    var o = opts || {};
    o.headers = headers(o.headers);
    var res = await fetch(path, o);
    if (res.status === 401) {
      tokenRow.hidden = false;
      throw new Error('管理口令无效，请重新输入');
    }
    var body = await res.json().catch(function () { return {}; });
    if (!res.ok) throw new Error(detailOf(body) || ('HTTP ' + res.status));
    return body;
  }

  // ---------------- 展示 ----------------
  var STATUS = {
    ok: ['已入库', 'st-ok'],
    changed: ['本地文件已变化，待更新', 'st-warn'],
    not_indexed: ['本地有 PDF，未入库', 'st-warn'],
    missing_pdf: ['文件夹中已无 PDF，更新后将移除', 'st-warn'],
    multiple_pdfs: ['存在多份 PDF，请只保留一份', 'st-bad']
  };

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function setStatus(text, cls) {
    statusEl.textContent = text || '';
    statusEl.className = cls || 'docs-muted';
  }

  function render(data) {
    tokenRow.hidden = !data.auth_required || !!localStorage.getItem(TOKEN_KEY);
    lastRows = data.documents || [];
    rowsEl.textContent = '';
    lastRows.forEach(function (d) {
      var tr = document.createElement('tr');
      tr.appendChild(el('td', '', d.chip_model));
      var st = STATUS[d.status] || [d.status, ''];
      tr.appendChild(el('td', st[1], st[0]));
      tr.appendChild(el('td', 'docs-muted', (d.pdfs || []).join('\n') || '无'));
      tr.appendChild(el('td', '', d.in_library ? String(d.parent_chunks) : '-'));
      rowsEl.appendChild(tr);
    });
    warnEl.textContent = '';
    (data.unrecognized_pdfs || []).forEach(function (name) {
      warnEl.appendChild(el('div', '', '无法识别型号的 PDF：' + name +
        '（文件名需包含型号，如 esp32s3）。重命名前无法更新。'));
    });
    var pending = lastRows.filter(function (d) {
      return d.status === 'changed' || d.status === 'not_indexed';
    }).length;
    if (pending) {
      warnEl.appendChild(el('div', 'st-warn', '有 ' + pending + ' 份文档待入库或更新，点击“更新资料”处理。'));
    }
    var removing = lastRows.filter(function (d) { return d.status === 'missing_pdf'; });
    if (removing.length) {
      warnEl.appendChild(el('div', 'st-warn', '点击“更新资料”后，将从库中移除：' +
        removing.map(function (d) { return d.chip_model; }).join('、') + '。'));
    }
    footEl.textContent = 'PDF 目录：' + data.raw_pdf_dir;
    syncBtn.disabled = !!data.busy;
  }

  function summarize(task) {
    var r = task.result || {};
    if (task.status === 'running') return '正在更新资料，解析可能需要一两分钟…';
    if (task.status === 'failed') return '更新未完成：' + (task.error || '请查看日志');
    var parts = [];
    (r.docs || []).forEach(function (d) {
      if (d.action === 'removed') parts.push(d.chip_model + ' 已从库中移除');
      else if (d.action === 'created') parts.push(d.chip_model + ' 已入库（' + d.added + ' 条勘误）');
      else if (d.action === 'updated') {
        parts.push(d.chip_model + ' 已更新（新增 ' + d.added + '，修改 ' + d.updated + '，删除 ' + d.deleted + '）');
      }
    });
    if (!parts.length) parts.push('文档没有变化');
    return '更新完成：' + parts.join('；');
  }

  function paintTask(task) {
    var running = task.status === 'running';
    setStatus(summarize(task), task.status === 'failed' ? 'st-bad' : (running ? '' : 'st-ok'));
    logEl.hidden = false;
    logEl.textContent = (task.log || []).slice(-14).join('\n');
    logEl.scrollTop = logEl.scrollHeight;
    syncBtn.disabled = running;
  }

  // ---------------- 后台任务跟踪 ----------------
  function follow(taskId) {
    followed = taskId;
    if (timer) clearInterval(timer);
    syncBtn.disabled = true;
    timer = setInterval(poll, 1500);
    poll();
  }

  async function poll() {
    if (!followed) return;
    var task;
    try {
      task = await api(BASE + '/tasks/' + followed);
    } catch (e) {
      stopFollow();
      setStatus(e.message + '。请点击“刷新”查看文档状态。', 'st-bad');
      syncBtn.disabled = false;
      return;
    }
    paintTask(task);
    if (task.status !== 'running') {
      stopFollow();
      await load();
    }
  }

  function stopFollow() {
    if (timer) clearInterval(timer);
    timer = null;
    followed = null;
  }

  async function load() {
    try {
      var data = await api(BASE);
      render(data);
      if (data.running_task) follow(data.running_task.id);
      else if (!followed) setStatus('');
    } catch (e) {
      setStatus(e.message, 'st-bad');
    }
  }

  // ---------------- 更新资料 ----------------
  async function sync() {
    var removing = lastRows.filter(function (d) { return d.status === 'missing_pdf'; });
    if (removing.length) {
      var names = removing.map(function (d) { return d.chip_model; }).join('、');
      if (!window.confirm('文件夹中已经没有这些芯片的 PDF：' + names +
                          '。\n更新后它们将从库中移除（把 PDF 放回文件夹可恢复）。\n是否继续？')) {
        return;
      }
    }
    try {
      var started = await api(BASE + '/sync', { method: 'POST' });
      follow(started.task.id);
    } catch (e) {
      setStatus(e.message, 'st-bad');
      await load();
    }
  }

  // ---------------- 事件 ----------------
  toggle.addEventListener('click', function () {
    isOpen = !isOpen;
    panel.hidden = !isOpen;
    toggle.classList.toggle('on', isOpen);
    toggle.setAttribute('aria-pressed', String(isOpen));
    if (isOpen) load();
    else if (!followed) stopFollow();
  });
  closeBtn.addEventListener('click', function () {
    isOpen = false;
    panel.hidden = true;
    toggle.classList.remove('on');
    toggle.setAttribute('aria-pressed', 'false');
  });

  tokenSave.addEventListener('click', function () {
    localStorage.setItem(TOKEN_KEY, tokenInput.value.trim());
    tokenRow.hidden = true;
    load();
  });
  tokenInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') tokenSave.click();
  });

  syncBtn.addEventListener('click', sync);
  reloadBtn.addEventListener('click', load);
})();
