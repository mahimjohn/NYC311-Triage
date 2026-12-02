
const predictionForm = document.getElementById("predictionForm");

if (!predictionForm) {
    console.error("Prediction form was not found.");
    throw new Error("Prediction form is missing from the page.");
}

const predictButton = document.getElementById("predictButton");
const predictionPlaceholder = document.getElementById("predictionPlaceholder");
const predictionResult = document.getElementById("predictionResult");

const resultStatus = document.getElementById("resultStatus");
const delayProbability = document.getElementById("delayProbability");
const probabilityFill = document.getElementById("probabilityFill");
const riskLevel = document.getElementById("riskLevel");
const decisionThreshold = document.getElementById("decisionThreshold");


function getFormValue(fieldName) {

    const field = predictionForm.elements[fieldName];

    if (!field) {
        return "";
    }

    return field.value.trim();
}


function showPredictionResult(result) {

    const probability = Number(result.delay_probability_percent);

    if (!Number.isFinite(probability)) {
        throw new Error("The server returned an invalid delay probability.");
    }

    const safeProbability = Math.min(100, Math.max(0, probability));

    predictionPlaceholder.classList.add("hidden");
    predictionResult.classList.remove("hidden");

    resultStatus.textContent = result.prediction_label || (
        Number(result.delay_prediction) === 1
            ? "Delayed (more than 7 days)"
            : "Not delayed (7 days or less)"
    );

    resultStatus.classList.toggle(
        "delayed",
        Number(result.delay_prediction) === 1
    );

    delayProbability.textContent =
        `${safeProbability.toFixed(1)}%`;

    probabilityFill.style.width =
        `${safeProbability}%`;

    probabilityFill.classList.remove(
        "high-risk",
        "medium-risk"
    );

    const risk = result.risk_level || "Unknown";

    riskLevel.textContent = risk;

    if (risk.toLowerCase() === "high") {

        probabilityFill.classList.add("high-risk");

    } else if (risk.toLowerCase() === "medium") {

        probabilityFill.classList.add("medium-risk");
    }

    const threshold = Number(result.threshold);

    decisionThreshold.textContent = Number.isFinite(threshold)
        ? `${(threshold * 100).toFixed(0)}%`
        : "50%";
}


function showPredictionError(message) {

    predictionPlaceholder.classList.remove("hidden");
    predictionResult.classList.add("hidden");

    const heading = predictionPlaceholder.querySelector("h3");
    const description = predictionPlaceholder.querySelector("p");

    heading.textContent = "Prediction Failed";
    description.textContent = message;
}


predictionForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    if (!predictionForm.reportValidity()) {
        return;
    }

    const requestData = {

        created_date: getFormValue("created_date"),

        agency: getFormValue("agency"),

        complaint_type: getFormValue("complaint_type"),

        descriptor: getFormValue("descriptor"),

        location_type: getFormValue("location_type"),

        incident_zip: getFormValue("incident_zip"),

        borough: getFormValue("borough"),

        city: getFormValue("city"),

        latitude: getFormValue("latitude"),

        longitude: getFormValue("longitude")
    };

    predictButton.disabled = true;
    predictButton.textContent = "Predicting...";

    try {

        const response = await fetch("/api/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(requestData)
        });

        const result = await response.json();

        if (!response.ok) {

            throw new Error(
                result.error || "The prediction request could not be completed."
            );
        }

        showPredictionResult(result);

    } catch (error) {

        console.error("Prediction request failed:", error);

        showPredictionError(
            error.message || "Unable to connect to the prediction service."
        );

    } finally {

        predictButton.disabled = false;
        predictButton.textContent = "Predict Service Delay";
    }

});


predictionForm.addEventListener("reset", function () {

    predictionResult.classList.add("hidden");
    predictionPlaceholder.classList.remove("hidden");

    const heading = predictionPlaceholder.querySelector("h3");
    const description = predictionPlaceholder.querySelector("p");

    heading.textContent = "Awaiting Prediction";

    description.textContent =
        "Enter complaint information and click the prediction button to see the result.";

    resultStatus.classList.remove("delayed");

    probabilityFill.style.width = "0%";

    probabilityFill.classList.remove(
        "high-risk",
        "medium-risk"
    );

    delayProbability.textContent = "--%";

    riskLevel.textContent = "--";

    decisionThreshold.textContent = "50%";
});
