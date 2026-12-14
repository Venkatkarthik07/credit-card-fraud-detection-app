const form = document.getElementById("predict-form");
const resultBox = document.getElementById("prediction-result");
const logsBody = document.getElementById("logs-body");

function setPreset(values) {
  for (const [key, val] of Object.entries(values)) {
    const input = form.elements[key];
    if (!input) continue;
    if (input.type === "checkbox") {
      input.checked = Boolean(val);
    } else {
      input.value = val;
    }
  }
}

document.getElementById("preset-legit").addEventListener("click", () => {
  setPreset({
    transaction_amount: 48.2,
    avg_customer_amount: 55.0,
    tx_frequency_1h: 1,
    tx_frequency_24h: 2,
    merchant_risk_score: 0.12,
    distance_from_home_km: 5.4,
    time_since_last_tx_min: 310,
    hour_of_day: 13,
    is_international: false,
    is_online: false,
  });
});

document.getElementById("preset-fraud").addEventListener("click", () => {
  setPreset({
    transaction_amount: 1950.0,
    avg_customer_amount: 60.0,
    tx_frequency_1h: 7,
    tx_frequency_24h: 11,
    merchant_risk_score: 0.89,
    distance_from_home_km: 420.0,
    time_since_last_tx_min: 3.0,
    hour_of_day: 2,
    is_international: true,
    is_online: true,
  });
});

async function refreshLogs() {
  const res = await fetch("/api/logs?limit=10");
  const data = await res.json();
  logsBody.innerHTML = "";
  (data.logs || []).forEach((row) => {
    const label = row.prediction === 1 ? "FRAUD" : "LEGIT";
    logsBody.innerHTML += `
      <tr>
        <td>#${row.id}</td>
        <td>$${Number(row.transaction_amount).toFixed(2)}</td>
        <td>${(row.fraud_probability * 100).toFixed(1)}%</td>
        <td>${row.risk_level}</td>
        <td>${label}</td>
      </tr>`;
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    transaction_amount: Number(form.elements.transaction_amount.value),
    avg_customer_amount: Number(form.elements.avg_customer_amount.value),
    tx_frequency_1h: Number(form.elements.tx_frequency_1h.value),
    tx_frequency_24h: Number(form.elements.tx_frequency_24h.value),
    merchant_risk_score: Number(form.elements.merchant_risk_score.value),
    distance_from_home_km: Number(form.elements.distance_from_home_km.value),
    time_since_last_tx_min: Number(form.elements.time_since_last_tx_min.value),
    hour_of_day: Number(form.elements.hour_of_day.value),
    is_international: form.elements.is_international.checked ? 1 : 0,
    is_online: form.elements.is_online.checked ? 1 : 0,
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  resultBox.classList.remove("hidden", "fraud", "legit");
  if (!res.ok) {
    resultBox.classList.add("fraud");
    resultBox.textContent = `Error: ${data.error || "Prediction failed"}`;
    return;
  }

  resultBox.classList.add(data.prediction === 1 ? "fraud" : "legit");
  resultBox.innerHTML = `
    <strong>${data.label}</strong> (Risk: ${data.risk_level})<br/>
    Fraud Probability: ${(data.fraud_probability * 100).toFixed(2)}% &bull; Logged as #${data.log_id}
  `;
  await refreshLogs();
});

refreshLogs();
