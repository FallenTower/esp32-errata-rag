/* 文档管理面板：上传 / 删除 / 对账并修复，并跟踪后台更新任务。
 * 删除只把 PDF 移入 .trash（不销毁），库中文档随之移除，使库与本地文件保持一致。 */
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
  var fileInput = document.getElementById('docs-file');
  var syncBtn = document.getElementById('docs-sync');
  var reloadBtn = document.getElementById('docs-reload');
  var statusEl = document.getElementById('docs-status');
  var logEl = document.getElementById('docs-log');
  var rowsEl = document.getElementById('docs-rows');
  var warnEl = document.getElementById('docs-warnings');
  var footEl = document.getElementById('docs-foot');

  var isOpen = false;
  var authRequired = false;
  var chipOf = {};       // 芯片型号 -> 行数据，删除时使用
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
    if (res.status === 204) return {};
    var body = await res.json().catch(function () { return {}; });
    if (!res.ok) throw new Error(detailOf(body) || ('HTTP ' + res.status));
    return body;
  }

  // ---------------- 展示 ----------------
  var STATUS = {
    ok: ['已入库', 'st-ok'],
    changed: ['本地文件已变化，待更新', 'st-warn'],
    not_indexed: ['本地有 PDF，未入库', 'st-warn'],
    missing_pdf: ['本地缺少 PDF', 'st-warn'],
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
    authRequired = !!data.auth_required;
    tokenRow.hidden = !authRequired || !!localStorage.getItem(TOKEN_KEY);
    chipOf = {};
    rowsEl.textContent = '';
    (data.documents || []).forEach(function (d) {
      chipOf[d.chip_model] = d;
      var tr = document.createElement('tr');
      tr.appendChild(el('td', '', d.chip_model));
      var st = STATUS[d.status] || [d.status, ''];
      tr.appendChild(el('td', st[1], st[0]));
      tr.appendChild(el('td', 'docs-muted', (d.pdfs || []).join('\n') || '无'));
      tr.appendChild(el('td', '', d.in_library ? String(d.parent_chunks) : '-'));
      var td = document.createElement('td');
      var del = el('button', 'btn-sm btn-danger', '删除');
      del.type = 'button';
      del.disabled = data.busy || !d.in_library;
      del.addEventListener('click', function () { removeDoc(d); });
      td.appendChild(del);
      tr.appendChild(td);
      rowsEl.appendChild(tr);
    });
    warnEl.textContent = '';
    (data.unrecognized_pdfs || []).forEach(function (name) {
      warnEl.appendChild(el('div', '', '无法识别型号的 PDF：' + name + '（文件名需包含型号，如 esp32s3）'));
    });
    var pending = (data.documents || []).filter(function (d) {
      return d.status === 'changed' || d.status === 'not_indexed';
    }).length;
    if (pending) {
      warnEl.appendChild(el('div', 'st-warn', '有 ' + pending + ' 份文档待入库或更新，点击“对账并修复”处理。'));
    }
    footEl.textContent = 'PDF 目录：' + data.raw_pdf_dir + '　删除的 PDF 移至：' + data.trash_dir +
      '（可随时恢复，确认不需要后手动清空）';
    setBusy(!!data.busy);
  }

  function setBusy(busy) {
    fileInput.disabled = busy;
    syncBtn.disabled = busy;
    Array.prototype.forEach.call(rowsEl.querySelectorAll('button'), function (b) { b.disabled = busy; });
  }

  function summarize(task) {
    var r = task.result || {};
    if (task.status === 'running') return '正在' + task.label + '，解析可能需要一两分钟…';
    if (task.status === 'failed') return task.label + '未完成：' + (task.error || '请查看日志');
    var parts = [];
    (r.docs || []).forEach(function (d) {
      if (d.action === 'removed') parts.push(d.chip_model + ' 已从库中移除');
      else if (d.action === 'created') parts.push(d.chip_model + ' 已入库（' + d.added + ' 条勘误）');
      else if (d.action === 'updated') {
        parts.push(d.chip_model + ' 已更新（新增 ' + d.added + '，修改 ' + d.updated + '，删除 ' + d.deleted + '）');
      }
    });
    if (!parts.length) parts.push('文档没有变化');
    return task.label + '完成：' + parts.join('；');
  }

  function paintTask(task) {
    var running = task.status === 'running';
    setStatus(summarize(task), task.status === 'failed' ? 'st-bad' : (running ? '' : 'st-ok'));
    logEl.hidden = false;
    logEl.textContent = (task.log || []).slice(-14).join('\n');
    logEl.scrollTop = logEl.scrollHeight;
  }

  // ---------------- 后台任务跟踪 ----------------
  function follow(taskId) {
    followed = taskId;
    if (timer) clearInterval(timer);
    setBusy(true);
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

  // ---------------- 操作 ----------------
  async function upload(files) {
    var list = Array.prototype.slice.call(files);
    for (var i = 0; i < list.length; i++) {
      var f = list[i];
      try {
        var info = await api(BASE + '/check?filename=' + encodeURIComponent(f.name));
        if (info.exists && !window.confirm('将替换 ' + info.chip_model + ' 的现有文档，旧 PDF 会移入 .trash。是否继续？')) {
          continue;
        }
        setStatus('正在上传 ' + f.name + '…');
        var started = await api(BASE + '?filename=' + encodeURIComponent(f.name), { method: 'POST', body: f });
        follow(started.task.id);
        await waitFollow();
      } catch (e) {
        setStatus(e.message, 'st-bad');
        await load();
        return;
      }
    }
    await load();
  }

  function waitFollow() {
    return new Promise(function (resolve) {
      var t = setInterval(function () {
        if (!followed) { clearInterval(t); resolve(); }
      }, 300);
    });
  }

  async function removeDoc(d) {
    var tips = ['将从库中移除 ' + d.chip_model + ' 的勘误文档。'];
    if (d.pdfs && d.pdfs.length) tips.push('本地 PDF（' + d.pdfs.join('、') + '）会移入 .trash，可随时恢复。');
    if (!window.confirm(tips.join('\n') + '\n是否继续？')) return;
    try {
      var started = await api(BASE + '/' + encodeURIComponent(d.doc_id), { method: 'DELETE' });
      follow(started.task.id);
    } catch (e) {
      setStatus(e.message, 'st-bad');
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

  fileInput.addEventListener('change', function () {
    var files = fileInput.files;
    fileInput.value = '';
    if (files && files.length) upload(files);
  });
  syncBtn.addEventListener('click', async function () {
    try {
      var started = await api(BASE + '/sync', { method: 'POST' });
      follow(started.task.id);
    } catch (e) {
      setStatus(e.message, 'st-bad');
    }
  });
  reloadBtn.addEventListener('click', load);
})();
