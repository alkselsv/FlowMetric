const dashboardStorageKey = 'flowmetric-interface-dashboards-v1';

const widgetCatalog = {
  visitors: { title: 'Посетители в наблюдении', kind: 'number', value: '30', note: 'Поток посетителей' },
  wait: { title: 'Среднее ожидание', kind: 'number', value: '9,4 с', note: 'Контроль SLA' },
  service: { title: 'Эпизоды обслуживания', kind: 'number', value: '2', note: 'Подтверждённые интервалы' },
  events: { title: 'Бизнес-события', kind: 'number', value: '9', note: 'Текущий клип' },
  f1: { title: 'F1 событий', kind: 'number', value: '88,9%', note: 'Качество событий' },
  reid: { title: 'Непрерывность ReID', kind: 'number', value: '91,8%', note: 'Сопоставление людей' },
  roles: { title: 'Точность ролей', kind: 'number', value: '93,3%', note: 'Классификация ролей' },
  states: { title: 'Состояния по времени', kind: 'bars', size: 'wide', note: 'Ожидание и потребление' },
  eventTypes: { title: 'События по типам', kind: 'typeBars', size: 'half', note: 'Распределение событий' },
  latest: { title: 'Последние события', kind: 'list', size: 'half', note: 'Хронология клипа' }
};

const templateWidgets = {
  operations: ['visitors', 'wait', 'service', 'events', 'states', 'f1'],
  quality: ['f1', 'reid', 'roles', 'eventTypes', 'latest'],
  blank: []
};

const defaultDashboards = [
  { id: 'dashboard-operations', name: 'Контроль обслуживания', widgets: [...templateWidgets.operations] },
  { id: 'dashboard-quality', name: 'Качество распознавания', widgets: [...templateWidgets.quality] }
];

const dashboardState = {
  dashboards: [],
  activeId: null,
  selectedTemplate: 'operations'
};

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];

function escapeHTML(value) {
  return String(value).replace(/[&<>'"]/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
  })[character]);
}

function loadDashboards() {
  const saved = localStorage.getItem(dashboardStorageKey);
  if (!saved) {
    dashboardState.dashboards = structuredClone(defaultDashboards);
  } else {
    try {
      const parsed = JSON.parse(saved);
      dashboardState.dashboards = Array.isArray(parsed) ? parsed : structuredClone(defaultDashboards);
    } catch {
      dashboardState.dashboards = structuredClone(defaultDashboards);
    }
  }
  dashboardState.activeId = dashboardState.dashboards[0]?.id || null;
}

function persistDashboards() {
  localStorage.setItem(dashboardStorageKey, JSON.stringify(dashboardState.dashboards));
}

function showToast(message) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove('show'), 1800);
}

function activeDashboard() {
  return dashboardState.dashboards.find(dashboard => dashboard.id === dashboardState.activeId);
}

function renderDashboardLibrary() {
  $('#dashboard-count').textContent = dashboardState.dashboards.length;
  $('#dashboard-list').innerHTML = dashboardState.dashboards.map((dashboard, index) => `
    <button class="dashboard-list-item ${dashboard.id === dashboardState.activeId ? 'active' : ''}" type="button" data-dashboard-id="${escapeHTML(dashboard.id)}">
      <span>${index + 1}</span>
      <span><b>${escapeHTML(dashboard.name)}</b><small>${dashboard.widgets.length} виджетов</small></span>
    </button>
  `).join('');

  $$('.dashboard-list-item').forEach(button => {
    button.addEventListener('click', () => {
      dashboardState.activeId = button.dataset.dashboardId;
      renderDashboardLibrary();
    });
  });
  renderDashboard();
}

function numberWidget(item) {
  return `<div class="widget-number">${item.value}</div>`;
}

function barWidget(type) {
  const heights = type === 'typeBars'
    ? [82, 58, 94, 68, 76, 46]
    : [90, 86, 96, 78, 83, 98, 72, 88, 91, 80, 93];
  const bars = heights.map(height => `<i style="height:${height}%"></i>`).join('');
  return `<div class="widget-bars">${bars}</div>${type === 'bars' ? '<div class="widget-foot">00:00 → 00:15</div>' : ''}`;
}

function listWidget() {
  return `<div class="widget-events">
    <div><span>Завершение обслуживания</span><time>00:14</time></div>
    <div><span>Начало обслуживания</span><time>00:12</time></div>
    <div><span>Посадка за стол</span><time>00:06</time></div>
  </div>`;
}

function widgetHTML(widgetId, index) {
  const item = widgetCatalog[widgetId];
  if (!item) return '';
  let body = '';
  if (item.kind === 'number') body = numberWidget(item);
  if (item.kind === 'bars' || item.kind === 'typeBars') body = barWidget(item.kind);
  if (item.kind === 'list') body = listWidget();
  return `<article class="dashboard-widget ${item.size || ''}" draggable="true" data-widget-index="${index}">
    <button class="widget-remove" type="button" data-widget-index="${index}" aria-label="Удалить виджет ${escapeHTML(item.title)}"><svg><use href="#i-close"/></svg></button>
    <div class="widget-title">${escapeHTML(item.title)}</div>${body}
  </article>`;
}

function renderDashboard() {
  const dashboard = activeDashboard();
  $('#dashboard-empty').classList.toggle('hidden', Boolean(dashboard));
  $('#dashboard-editor').classList.toggle('active', Boolean(dashboard));
  if (!dashboard) return;

  $('#active-dashboard-name').textContent = dashboard.name;
  $('#dashboard-grid').innerHTML = dashboard.widgets.map(widgetHTML).join('');

  $$('.widget-remove').forEach(button => {
    button.addEventListener('click', event => {
      event.stopPropagation();
      removeWidget(Number(button.dataset.widgetIndex));
    });
  });

  $$('.dashboard-widget').forEach(widget => {
    widget.addEventListener('dragstart', event => {
      event.dataTransfer.setData('text/plain', widget.dataset.widgetIndex);
    });
    widget.addEventListener('dragover', event => {
      event.preventDefault();
      widget.classList.add('drag-over');
    });
    widget.addEventListener('dragleave', () => widget.classList.remove('drag-over'));
    widget.addEventListener('drop', event => {
      event.preventDefault();
      widget.classList.remove('drag-over');
      reorderWidgets(Number(event.dataTransfer.getData('text/plain')), Number(widget.dataset.widgetIndex));
    });
  });
}

function renderWidgetPicker() {
  $('#widget-picker').innerHTML = Object.entries(widgetCatalog).map(([id, item]) => `
    <button class="widget-choice" type="button" data-widget-id="${id}">
      <b>${escapeHTML(item.title)}</b><small>${escapeHTML(item.note)}</small>
    </button>
  `).join('');
  $$('.widget-choice').forEach(button => {
    button.addEventListener('click', () => addWidget(button.dataset.widgetId));
  });
}

function addWidget(widgetId) {
  const dashboard = activeDashboard();
  if (!dashboard || !widgetCatalog[widgetId]) return;
  dashboard.widgets.push(widgetId);
  persistDashboards();
  $('#widget-picker').classList.remove('open');
  renderDashboardLibrary();
  showToast('Виджет добавлен');
}

function removeWidget(index) {
  const dashboard = activeDashboard();
  if (!dashboard || !dashboard.widgets[index]) return;
  dashboard.widgets.splice(index, 1);
  persistDashboards();
  renderDashboardLibrary();
  showToast('Виджет удалён');
}

function reorderWidgets(from, to) {
  const dashboard = activeDashboard();
  if (!dashboard || from === to || from < 0 || to < 0) return;
  const [moved] = dashboard.widgets.splice(from, 1);
  dashboard.widgets.splice(to, 0, moved);
  persistDashboards();
  renderDashboard();
}

function createDashboard() {
  const input = $('#dashboard-name');
  const name = input.value.trim() || 'Новый дашборд';
  const dashboard = {
    id: `dashboard-${Date.now()}`,
    name,
    widgets: [...templateWidgets[dashboardState.selectedTemplate]]
  };
  dashboardState.dashboards.push(dashboard);
  dashboardState.activeId = dashboard.id;
  persistDashboards();
  $('#modal-toggle').checked = false;
  $('#tab-dashboards').checked = true;
  input.value = 'Контроль обслуживания';
  renderDashboardLibrary();
  showToast('Дашборд создан');
}

function deleteDashboard() {
  const dashboard = activeDashboard();
  if (!dashboard || !window.confirm(`Удалить дашборд «${dashboard.name}»?`)) return;
  dashboardState.dashboards = dashboardState.dashboards.filter(item => item.id !== dashboard.id);
  dashboardState.activeId = dashboardState.dashboards[0]?.id || null;
  persistDashboards();
  renderDashboardLibrary();
  showToast('Дашборд удалён');
}

function bindDashboardUI() {
  $('#create-dashboard').addEventListener('click', createDashboard);
  $('#dashboard-name').addEventListener('keydown', event => {
    if (event.key === 'Enter') createDashboard();
  });
  $('#add-widget').addEventListener('click', () => $('#widget-picker').classList.toggle('open'));
  $('#delete-dashboard').addEventListener('click', deleteDashboard);
  $('#dashboard-modal').addEventListener('click', event => {
    if (event.target === $('#dashboard-modal')) $('#modal-toggle').checked = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') $('#modal-toggle').checked = false;
  });
  $$('.template-card').forEach(button => {
    button.addEventListener('click', () => {
      dashboardState.selectedTemplate = button.dataset.template;
      $$('.template-card').forEach(card => card.classList.toggle('selected', card === button));
    });
  });
  $$('label[for="modal-toggle"]').forEach(label => {
    if (!label.classList.contains('modal-close')) {
      label.addEventListener('click', () => setTimeout(() => $('#dashboard-name').focus(), 30));
    }
  });
}

loadDashboards();
renderWidgetPicker();
bindDashboardUI();
renderDashboardLibrary();
