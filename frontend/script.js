const apiBase = window.location.protocol === 'file:'
  ? 'http://127.0.0.1:8000'
  : window.location.origin;
const emailInput = document.getElementById('emailInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultBox = document.getElementById('resultBox');
const apiStatus = document.getElementById('apiStatus');
const refreshHistoryBtn = document.getElementById('refreshHistoryBtn');
const historyRows = document.getElementById('historyRows');
const historyMessage = document.getElementById('historyMessage');

function setHistorySummary(summary) {
  document.getElementById('historyTotal').textContent = Number(summary.total) || 0;
  document.getElementById('historyPhishing').textContent = Number(summary.phishing) || 0;
  document.getElementById('historySpam').textContent = Number(summary.spam) || 0;
  document.getElementById('historyLegitimate').textContent = Number(summary.legitimate) || 0;
}

function formatHistoryDate(value) {
  if (!value) return 'Unknown';
  const date = new Date(`${value}${/Z|[+-]\d{2}:\d{2}$/.test(value) ? '' : 'Z'}`);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function historyDetails(record) {
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  const body = document.createElement('p');
  details.className = 'history-email-details';
  summary.textContent = 'View saved email';
  body.textContent = record.body || 'No email body was saved.';
  details.append(summary, body);
  if (record.urls) {
    const urls = document.createElement('p');
    urls.textContent = `Links: ${record.urls}`;
    details.append(urls);
  }
  if (record.explanation) {
    const explanation = document.createElement('p');
    explanation.textContent = `Explanation: ${record.explanation}`;
    details.append(explanation);
  }
  return details;
}

function renderHistory(records) {
  historyRows.replaceChildren();
  records.forEach(record => {
    const row = document.createElement('tr');
    const emailCell = document.createElement('td');
    const title = document.createElement('div');
    const predictionCell = document.createElement('td');
    const prediction = document.createElement('span');
    const riskCell = document.createElement('td');
    const risk = document.createElement('span');
    const dateCell = document.createElement('td');

    title.className = 'history-email-title';
    title.textContent = record.subject || '(No subject)';
    emailCell.append(title, historyDetails(record));
    prediction.className = 'history-badge';
    prediction.textContent = record.predicted_class || 'Unknown';
    const predictionClass = prediction.textContent.toLowerCase();
    prediction.classList.add(predictionClass === 'phishing' || predictionClass === 'spam'
      ? 'is-danger'
      : predictionClass === 'legitimate' ? 'is-safe' : 'is-warning');
    predictionCell.append(prediction);
    risk.className = 'history-badge';
    risk.textContent = record.risk_level || 'Unknown';
    risk.classList.add(risk.textContent.toLowerCase() === 'low' ? 'is-safe'
      : risk.textContent.toLowerCase() === 'high' ? 'is-danger' : 'is-warning');
    riskCell.append(risk);
    dateCell.textContent = formatHistoryDate(record.created_at);
    row.append(emailCell, predictionCell, riskCell, dateCell);
    historyRows.append(row);
  });
}

async function loadHistory() {
  refreshHistoryBtn.disabled = true;
  historyMessage.classList.remove('is-error');
  historyMessage.textContent = 'Loading saved detections…';
  try {
    const [historyResponse, summaryResponse] = await Promise.all([
      fetch(`${apiBase}/history?limit=20`),
      fetch(`${apiBase}/dashboard`),
    ]);
    if (!historyResponse.ok || !summaryResponse.ok) {
      throw new Error(`History request failed (history: ${historyResponse.status}, summary: ${summaryResponse.status}).`);
    }
    const [historyData, summary] = await Promise.all([
      historyResponse.json(),
      summaryResponse.json(),
    ]);
    if (!Array.isArray(historyData.history)) {
      throw new Error('The history API returned an invalid response.');
    }
    setHistorySummary(summary);
    renderHistory(historyData.history);
    historyMessage.textContent = historyData.enabled === false
      ? 'Detection history is disabled for this public deployment.'
      : historyData.history.length
        ? `Showing the ${historyData.history.length} most recent detections.`
        : 'No detections have been saved yet.';
  } catch (error) {
    console.error('Detection history could not be loaded', error);
    historyMessage.classList.add('is-error');
    historyMessage.textContent = `Could not load detection history: ${error.message}`;
  } finally {
    refreshHistoryBtn.disabled = false;
  }
}

function ensureResultsUI() {
  const requiredIds = ['resultState', 'resultDescription', 'resultFeedback', 'predictionGrid', 'triggerList'];
  if (requiredIds.every(id => document.getElementById(id))) return;
  if (!resultBox) throw new Error('The email analysis results panel is missing from the page.');

  const heading = document.createElement('div');
  const headingCopy = document.createElement('div');
  const eyebrow = document.createElement('span');
  const title = document.createElement('h2');
  const state = document.createElement('span');
  const description = document.createElement('p');
  const feedback = document.createElement('p');
  const predictions = document.createElement('div');
  const triggerSection = document.createElement('div');
  const triggerHeading = document.createElement('h3');
  const triggers = document.createElement('div');
  const disclaimer = document.createElement('p');

  resultBox.className = 'panel result-panel result-box is-hidden';
  resultBox.setAttribute('aria-live', 'polite');
  heading.className = 'result-section-heading';
  headingCopy.append(eyebrow, title);
  eyebrow.className = 'summary-label';
  eyebrow.textContent = 'ANALYSIS RESULTS';
  title.id = 'resultsHeading';
  title.textContent = 'Email assessment';
  state.className = 'result-state';
  state.id = 'resultState';
  heading.append(headingCopy, state);
  description.className = 'result-copy';
  description.id = 'resultDescription';
  feedback.className = 'result-feedback';
  feedback.id = 'resultFeedback';
  feedback.hidden = true;
  predictions.className = 'prediction-grid';
  predictions.id = 'predictionGrid';
  triggerSection.className = 'trigger-section';
  triggerHeading.textContent = 'Words and signals that triggered this assessment';
  triggers.className = 'trigger-list';
  triggers.id = 'triggerList';
  triggerSection.append(triggerHeading, triggers);
  disclaimer.className = 'result-disclaimer';
  disclaimer.textContent = 'Class percentages are trained-model estimates, not guarantees. Trigger words and sender/link flags are rule-based clues, not proof.';
  resultBox.replaceChildren(heading, description, feedback, predictions, triggerSection, disclaimer);
}

ensureResultsUI();

function parseEmail(content) {
  const subjectMatch = content.match(/^Subject\s*:\s*(.+)$/im);
  const fromMatch = content.match(/^From\s*:\s*(.+)$/im);
  const addressMatch = content.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i);
  const subject = subjectMatch ? subjectMatch[1].trim() : 'Pasted email';
  const body = content
    .replace(/^(?:from|to|date|sent|subject|cc|reply-to)\s*:[^\r\n]*(?:\r?\n|$)/gim, '')
    .trim() || content.trim();
  const urls = [...content.matchAll(/\bhttps?:\/\/[^\s<>"']+/gi)]
    .map(match => match[0].replace(/[),.!?;:]+$/, ''));

  return { subject, body, urls, from: fromMatch ? fromMatch[1] : addressMatch ? addressMatch[0] : '' };
}

function normalizeBrandLookalikes(value) {
  const substitutions = { '0': 'o', '1': 'l', '3': 'e', '5': 's', '8': 'b' };
  return value.toLowerCase().replace(/[013458]/g, character => substitutions[character]);
}

function countMatches(text, pattern) {
  return (text.match(pattern) || []).length;
}

function isSuspiciousUrl(value) {
  try {
    const url = new URL(value);
    const domain = url.hostname.toLowerCase();
    const shorteners = ['bit.ly', 'tinyurl.com', 'goo.gl', 'ow.ly', 't.co', 'is.gd', 'tiny.cc', 'buff.ly', 'lnkd.in'];
    const labels = domain.split('.');
    const isIpAddress = /^\d{1,3}(?:\.\d{1,3}){3}$/.test(domain);
    const isShortener = shorteners.some(shortener => domain === shortener || domain.endsWith(`.${shortener}`));
    const hasManySubdomains = labels.length > 3;
    const hasSuspiciousPath = /(?:login|verify|secure|update|confirm|bank|account|click|urgent)/i.test(url.pathname);
    return url.protocol !== 'https:' || isIpAddress || isShortener || hasManySubdomains || hasSuspiciousPath;
  } catch {
    return true;
  }
}

function getSignals(email, data) {
  const text = `${email.subject} ${email.body}`.toLowerCase();
  const urgency = countMatches(text, /\b(?:urgent|immediately|asap|now|today|confirm|verify|expires?|deadline|act now)\b/g);
  const sensitive = countMatches(text, /\b(?:password|credentials?|username|login|account|identity|ssn|social security|bank|card number)\b/g);
  const riskyUrls = email.urls.filter(isSuspiciousUrl);
  const brandDomains = {
    paypal: 'paypal.com',
    microsoft: 'microsoft.com',
    google: 'google.com',
    amazon: 'amazon.com',
    apple: 'apple.com',
  };
  const senderDomainMatch = email.from.match(/@([a-z0-9.-]+\.[a-z]{2,})/i);
  const senderDomain = senderDomainMatch ? senderDomainMatch[1].toLowerCase() : '';
  const normalizedText = normalizeBrandLookalikes(text);
  const normalizedSenderDomain = normalizeBrandLookalikes(senderDomain).replace(/[^a-z0-9]/g, '');
  const mentionedBrand = Object.keys(brandDomains).find(brand => normalizedText.includes(brand));
  const senderBrand = Object.keys(brandDomains).find(brand => normalizedSenderDomain.includes(brand));
  const spoofingBrand = mentionedBrand || senderBrand;
  const officialBrandDomain = spoofingBrand ? brandDomains[spoofingBrand] : '';
  const usesOfficialBrandDomain = senderDomain === officialBrandDomain ||
    senderDomain.endsWith(`.${officialBrandDomain}`);
  const spoofing = Boolean(spoofingBrand && senderDomain && !usesOfficialBrandDomain) ? 1 : 0;
  const suspiciousTerms = Array.isArray(data.suspicious_terms) ? data.suspicious_terms : [];
  const indicators = {
    urgency: Math.min(urgency, 6),
    sensitive: Math.min(sensitive, 6),
    spoofing,
    links: Math.min(riskyUrls.length, 6),
  };
  const probabilities = data.probabilities || {};
  const modelPhishingProbability = Number(probabilities.phishing) || 0;
  const phishingScore = Math.min(
    100,
    Math.min(urgency, 2) * 10 +
    Math.min(sensitive, 2) * 15 +
    Math.min(riskyUrls.length, 2) * 15 +
    spoofing * 30,
  );
  const score = Math.round(Math.max(
    Number(probabilities.spam) || 0,
    modelPhishingProbability,
    phishingScore / 100,
  ) * 100);

  return {
    indicators,
    score,
    phishingScore,
    suspiciousTerms,
    spoofing,
    spoofingBrand,
    senderDomain,
    suspiciousUrlCount: riskyUrls.length,
    totalUrls: email.urls.length,
    flagCount: Object.values(indicators).filter(value => value > 0).length,
    urgencyCount: urgency,
  };
}

function setIndicator(name, value) {
  document.getElementById(`${name}Value`).textContent = value;
  document.getElementById(`${name}Bar`).style.height = `${Math.min(value, 6) / 6 * 68}%`;
}

function updateDashboard(data, email) {
  const signals = getSignals(email, data);
  const level = signals.score >= 60 ? 'High' : signals.score >= 35 ? 'Medium' : 'Low';
  const score = document.getElementById('riskScore');
  const meter = document.getElementById('riskMeter');
  const caption = document.getElementById('riskCaption');

  score.textContent = `${signals.score}`;
  meter.style.width = `${signals.score}%`;
  meter.style.background = signals.score >= 60 ? '#ef4444' : signals.score >= 35 ? '#ff9b24' : '#2eae71';
  caption.textContent = `${level.toUpperCase()} RISK`;
  document.getElementById('flagCount').textContent = signals.flagCount;
  document.getElementById('linksFound').textContent = signals.totalUrls;
  document.getElementById('suspiciousLinks').textContent = signals.suspiciousUrlCount ? 'Yes' : 'No';
  document.getElementById('urgentTriggers').textContent = signals.urgencyCount;
  document.getElementById('urgencyBar').style.background = '#ff781b';
  setIndicator('urgency', signals.indicators.urgency);
  setIndicator('sensitive', signals.indicators.sensitive);
  setIndicator('spoofing', signals.indicators.spoofing);
  setIndicator('links', signals.indicators.links);
}

function showResult(data, email) {
  const predictedClass = data.predicted_class || 'Needs Manual Review';
  const signals = getSignals(email, data);
  const values = data.probabilities || {};
  const modelPhishing = predictedClass.toLowerCase() === 'phishing';
  const isPhishing = modelPhishing || signals.phishingScore >= 50;
  const isSpam = predictedClass.toLowerCase() === 'spam';
  const isThreat = isPhishing || isSpam;
  const resultState = document.getElementById('resultState');
  const description = document.getElementById('resultDescription');
  const feedback = document.getElementById('resultFeedback');
  const likelySafe = predictedClass.toLowerCase() === 'legitimate' && !isPhishing;
  resultState.className = `result-state ${isThreat ? 'is-danger' : likelySafe ? 'is-safe' : 'is-warning'}`;
  resultState.textContent = isPhishing
    ? modelPhishing ? '⚠️ Phishing detected' : '⚠️ Potential phishing signals'
    : isSpam
      ? '⚠️ Spam detected'
      : likelySafe
        ? '✅ Likely legitimate'
        : '🔎 Needs review';
  const riskLevel = signals.score >= 60 ? 'High' : signals.score >= 35 ? 'Medium' : 'Low';
  description.textContent = `${riskLevel} risk · ${isThreat ? 'Review the sender and links before taking action.' : 'Be cautious with unexpected requests.'}`;
  if (modelPhishing) {
    description.textContent = `${riskLevel} risk · Model estimates ${Math.round((Number(values.phishing) || 0) * 100)}% phishing probability. Review the sender and links before taking action.`;
  } else if (isPhishing) {
    const legitimatePercent = Math.round((Number(values.legitimate) || 0) * 100);
    description.textContent = `${riskLevel} risk · ${signals.phishingScore}% rule-based phishing indicators. The model's ${legitimatePercent}% legitimate score is not a safety guarantee.`;
  }
  feedback.hidden = true;
  feedback.textContent = '';

  const cards = [
    {
      title: 'Phishing',
      value: Math.round((Number(values.phishing) || 0) * 100),
      note: 'Trained model probability',
      tone: 'phishing',
    },
    {
      title: 'Spam',
      value: Math.round((Number(values.spam) || 0) * 100),
      note: 'Trained model probability',
      tone: 'spam',
    },
    {
      title: isPhishing ? 'Legitimate model score' : 'No danger / legitimate',
      value: Math.round((Number(values.legitimate) || 0) * 100),
      note: isPhishing
        ? 'Model score only; not a safety verdict.'
        : 'Trained model probability; not a safety guarantee',
      tone: 'legitimate',
    },
  ];
  const predictionGrid = document.getElementById('predictionGrid');
  predictionGrid.replaceChildren(...cards.map(card => {
    const section = document.createElement('section');
    const heading = document.createElement('h3');
    const percentage = document.createElement('strong');
    const meter = document.createElement('div');
    const fill = document.createElement('span');
    const note = document.createElement('p');

    section.className = `prediction-card prediction-${card.tone}${card.tone === 'legitimate' && isPhishing ? ' prediction-conflicted' : ''}`;
    heading.textContent = card.title;
    percentage.className = 'prediction-value';
    percentage.textContent = `${card.value}%`;
    meter.className = 'prediction-meter';
    meter.setAttribute('aria-label', `${card.title}: ${card.value}%`);
    fill.style.width = `${card.value}%`;
    meter.append(fill);
    note.textContent = card.note;
    section.append(heading, percentage, meter, note);
    return section;
  }));

  const triggers = [...signals.suspiciousTerms];
  if (signals.suspiciousUrlCount) triggers.push(`${signals.suspiciousUrlCount} suspicious link(s)`);
  if (signals.spoofing) {
    triggers.push(`sender-domain look-alike: ${signals.senderDomain}`);
  }
  const triggerList = document.getElementById('triggerList');
  if (triggers.length) {
    triggerList.replaceChildren(...[...new Set(triggers)].map(trigger => {
      const chip = document.createElement('span');
      chip.className = 'trigger-chip';
      chip.textContent = trigger;
      return chip;
    }));
  } else {
    const empty = document.createElement('p');
    empty.className = 'no-triggers';
    empty.textContent = 'No configured warning words or link/sender signals were found.';
    triggerList.replaceChildren(empty);
  }

  resultBox.className = 'panel result-panel result-box';
  updateDashboard(data, email);
  resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function setLoading(loading) {
  analyzeBtn.disabled = loading;
  analyzeBtn.innerHTML = loading
    ? '<span aria-hidden="true">⏳</span> Analyzing…'
    : '<span aria-hidden="true">🔎</span> Analyze Email';
}

function showError(message) {
  resultBox.className = 'panel result-panel result-box is-error';
  document.getElementById('resultState').textContent = '';
  document.getElementById('resultDescription').textContent = '';
  document.getElementById('predictionGrid').replaceChildren();
  document.getElementById('triggerList').replaceChildren();
  const feedback = document.getElementById('resultFeedback');
  feedback.className = 'result-feedback is-error';
  feedback.textContent = message;
  feedback.hidden = false;
  resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function setApiStatus(connected) {
  apiStatus.classList.toggle('is-offline', !connected);
  apiStatus.lastChild.textContent = connected ? ' API connected' : ' API offline';
}

async function checkApi() {
  try {
    const response = await fetch(`${apiBase}/health`);
    setApiStatus(response.ok);
  } catch (error) {
    setApiStatus(false);
    console.error('API health check failed', error);
  }
}

async function analyzeEmail() {
  const content = emailInput.value.trim();
  if (!content) {
    showError('Paste an email before starting the analysis.');
    emailInput.focus();
    return;
  }

  const email = parseEmail(content);
  const modelBody = email.from ? `From: ${email.from}\n${email.body}` : email.body;
  resultBox.className = 'panel result-panel result-box';
  const feedback = document.getElementById('resultFeedback');
  feedback.className = 'result-feedback is-loading';
  feedback.textContent = 'Analyzing email with the local threat detection model…';
  feedback.hidden = false;
  document.getElementById('resultState').textContent = '';
  document.getElementById('resultDescription').textContent = '';
  document.getElementById('predictionGrid').replaceChildren();
  document.getElementById('triggerList').replaceChildren();
  setLoading(true);

  try {
    let response;
    try {
      response = await fetch(`${apiBase}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ subject: email.subject, body: modelBody, urls: email.urls }),
      });
    } catch {
      setApiStatus(false);
      throw new Error('Cannot reach the API. Start the backend, then try the analysis again.');
    }

    setApiStatus(true);
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map(item => item.msg).join('; ')
        : data.detail || `Request failed with status ${response.status}`;
      throw new Error(detail);
    }

    showResult(data, email);
    loadHistory();
  } catch (error) {
    console.error('Email analysis failed', error);
    showError(`Analysis failed: ${error.message}`);
  } finally {
    setLoading(false);
  }
}

analyzeBtn.addEventListener('click', analyzeEmail);
refreshHistoryBtn.addEventListener('click', loadHistory);

checkApi();
loadHistory();
