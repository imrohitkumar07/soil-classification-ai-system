const fileInput = document.getElementById("soilImage");
const previewImage = document.getElementById("previewImage");
const previewPlaceholder = document.getElementById("previewPlaceholder");
const predictButton = document.getElementById("predictButton");
const loadingBox = document.getElementById("loadingBox");
const statusMessage = document.getElementById("statusMessage");
const resultsSection = document.getElementById("resultsSection");

const soilTypeValue = document.getElementById("soilTypeValue");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceBadge = document.getElementById("confidenceBadge");
const textureValue = document.getElementById("textureValue");
const moistureValue = document.getElementById("moistureValue");
const cropList = document.getElementById("cropList");
const soilPredictionList = document.getElementById("soilPredictionList");
const patchVotingList = document.getElementById("patchVotingList");

let previewObjectUrl = null;

// Check backend status once when the page opens.
document.addEventListener("DOMContentLoaded", async () => {
  await checkBackendStatus();
});

// Show a preview when the user selects an image.
fileInput.addEventListener("change", handleImageSelection);

// Send the image to the FastAPI backend.
predictButton.addEventListener("click", handlePrediction);

function handleImageSelection() {
  const selectedFile = fileInput.files[0];
  clearResults();

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }

  if (!selectedFile) {
    previewImage.classList.add("hidden");
    previewImage.removeAttribute("src");
    previewPlaceholder.classList.remove("hidden");
    hideAlert();
    return;
  }

  previewObjectUrl = URL.createObjectURL(selectedFile);
  previewImage.src = previewObjectUrl;
  previewImage.classList.remove("hidden");
  previewPlaceholder.classList.add("hidden");
  showAlert("Image uploaded successfully. Click Predict to continue.", "success");
}

async function handlePrediction() {
  const selectedFile = fileInput.files[0];

  if (!selectedFile) {
    showAlert("Please upload an image first", "warning");
    return;
  }

  setLoadingState(true);
  hideAlert();

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      clearResults();
      showAlert("Prediction failed. Check backend", "error");
      return;
    }

    const result = await response.json();

    if (!isValidPrediction(result)) {
      clearResults();
      showAlert("Prediction failed. Check backend", "error");
      return;
    }

    renderResults(result);
    if (result.low_confidence) {
      showAlert(
        "Low confidence prediction. The model is uncertain — consider uploading a clearer image.",
        "warning"
      );
    } else {
      showAlert("Prediction completed successfully.", "success");
    }
  } catch (error) {
    clearResults();
    showAlert("Server error. Please try again later", "error");
  } finally {
    setLoadingState(false);
  }
}

async function checkBackendStatus() {
  try {
    const response = await fetch("/health");
    const result = await response.json();

    if (!(response.ok && result.model_loaded)) {
      showAlert("Prediction failed. Check backend", "error");
    }
  } catch (error) {
    showAlert("Server error. Please try again later", "error");
  }
}

function setLoadingState(isLoading) {
  loadingBox.classList.toggle("hidden", !isLoading);
  predictButton.disabled = isLoading;
  predictButton.textContent = isLoading ? "Predicting..." : "Predict";
}

function showAlert(message, type) {
  statusMessage.textContent = message;
  statusMessage.classList.remove(
    "alert-hidden",
    "alert-success",
    "alert-error",
    "alert-warning"
  );
  statusMessage.classList.add(`alert-${type}`);

  requestAnimationFrame(() => {
    statusMessage.classList.add("alert-visible");
  });
}

function hideAlert() {
  statusMessage.classList.remove("alert-visible");
  statusMessage.classList.add("alert-hidden");
}

function isValidPrediction(result) {
  return Boolean(
    result &&
      result.soil_type &&
      typeof result.confidence_score === "number" &&
      Array.isArray(result.top_3_crop_recommendations)
  );
}

function renderResults(result) {
  soilTypeValue.textContent = result.soil_type || "-";
  confidenceValue.textContent = formatPercent(result.confidence_score);
  textureValue.textContent = result.texture || "-";
  moistureValue.textContent = result.moisture_level || "-";

  // Show confidence level badge.
  const level = result.confidence_level || "medium";
  confidenceBadge.textContent = level;
  confidenceBadge.className = `confidence-badge badge-${level}`;
  confidenceBadge.hidden = false;

  renderCropCards(result.top_3_crop_recommendations || []);
  renderSoilPredictionCards(result.top_3_soil_predictions || []);
  renderPatchVotingCards(result.patch_voting, result);

  resultsSection.classList.remove("hidden");
}

function renderCropCards(crops) {
  cropList.innerHTML = "";

  crops.forEach((item) => {
    const card = document.createElement("div");
    card.className = "list-item";
    card.innerHTML = `
      <strong>${item.crop}</strong>
      <p>${item.reason}</p>
    `;
    cropList.appendChild(card);
  });
}

function renderSoilPredictionCards(predictions) {
  soilPredictionList.innerHTML = "";

  predictions.forEach((item) => {
    const card = document.createElement("div");
    card.className = "list-item";
    card.innerHTML = `
      <strong>${item.soil_type}</strong>
      <p>Confidence: ${formatPercent(item.confidence)}</p>
    `;
    soilPredictionList.appendChild(card);
  });
}

function renderPatchVotingCards(patchVoting, result) {
  patchVotingList.innerHTML = "";

  if (!patchVoting || !patchVoting.patch_count) {
    return;
  }

  const summaryCard = document.createElement("div");
  summaryCard.className = "list-item";
  summaryCard.innerHTML = `
    <strong>${patchVoting.vote_winner}</strong>
    <p>
      ${patchVoting.winner_votes}/${patchVoting.patch_count} patches voted for this class
      (${formatPercent(patchVoting.winner_vote_ratio)}). Final prediction blends
      the full image result (${result.global_prediction || "-"}) with local patch votes.
    </p>
  `;
  patchVotingList.appendChild(summaryCard);

  (patchVoting.top_patch_votes || []).forEach((item) => {
    const card = document.createElement("div");
    card.className = "list-item";
    card.innerHTML = `
      <strong>${item.soil_type}</strong>
      <p>Votes: ${item.votes}/${patchVoting.patch_count} (${formatPercent(item.vote_ratio)})</p>
    `;
    patchVotingList.appendChild(card);
  });
}

function clearResults() {
  resultsSection.classList.add("hidden");
  soilTypeValue.textContent = "-";
  confidenceValue.textContent = "-";
  textureValue.textContent = "-";
  moistureValue.textContent = "-";
  confidenceBadge.hidden = true;
  confidenceBadge.className = "confidence-badge";
  cropList.innerHTML = "";
  soilPredictionList.innerHTML = "";
  patchVotingList.innerHTML = "";
}

function formatPercent(value) {
  return `${((value || 0) * 100).toFixed(2)}%`;
}
