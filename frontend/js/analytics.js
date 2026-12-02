
let monthlyChart = null;
let boroughChart = null;
let delayChart = null;
let categoryChart = null;


async function loadAnalytics() {

    const status = document.getElementById("analyticsStatus");

    status.textContent = "Loading analytics data...";

    try {

        const response = await fetch("/api/dashboard?days=all");

        if (!response.ok) {
            throw new Error("Unable to fetch analytics data.");
        }

        const data = await response.json();

        updateAnalyticsKPIs(data.summary);
        createMonthlyChart(data.trends);
        createBoroughChart(data.boroughs);
        createDelayChart(data.summary);
        createCategoryChart(data.categories);
        updateInsights(data);

        status.textContent = "Analytics data loaded successfully.";

    } catch (error) {

        console.error("Analytics error:", error);

        status.textContent = "Unable to load analytics. Check the Flask server.";
    }
}


function updateAnalyticsKPIs(summary) {

    document.getElementById("analyticsTotal").textContent =
        Number(summary.total_complaints).toLocaleString("en-US");

    document.getElementById("analyticsDelayed").textContent =
        Number(summary.delayed_complaints).toLocaleString("en-US");

    document.getElementById("analyticsAverage").textContent =
        `${Number(summary.average_resolution_days).toFixed(2)} days`;

    document.getElementById("analyticsDelayRate").textContent =
        `${Number(summary.delay_rate).toFixed(2)}%`;
}


function createMonthlyChart(trends) {

    const ctx = document.getElementById("monthlyTrendChart");

    if (monthlyChart) {
        monthlyChart.destroy();
    }

    monthlyChart = new Chart(ctx, {

        type: "line",

        data: {
            labels: trends.labels,

            datasets: [{
                label: "Complaints",
                data: trends.values,
                borderColor: "#1856ad",
                backgroundColor: "rgba(24, 86, 173, 0.10)",
                fill: true,
                tension: 0.3,
                pointRadius: 2,
                pointHoverRadius: 5
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            interaction: {
                intersect: false,
                mode: "index"
            },

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    ticks: {
                        maxTicksLimit: 12
                    }
                },

                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Complaint count"
                    }
                }
            }
        }
    });
}


function createBoroughChart(boroughs) {

    const ctx = document.getElementById("analyticsBoroughChart");

    if (boroughChart) {
        boroughChart.destroy();
    }

    boroughChart = new Chart(ctx, {

        type: "bar",

        data: {
            labels: boroughs.labels,

            datasets: [{
                label: "Complaints",
                data: boroughs.values,
                backgroundColor: "#3985d6",
                borderRadius: 5
            }]
        },

        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    beginAtZero: true
                }
            }
        }
    });
}


function createDelayChart(summary) {

    const total = Number(summary.total_complaints);
    const delayed = Number(summary.delayed_complaints);
    const notDelayed = Math.max(0, total - delayed);

    const ctx = document.getElementById("delayDistributionChart");

    if (delayChart) {
        delayChart.destroy();
    }

    delayChart = new Chart(ctx, {

        type: "doughnut",

        data: {
            labels: ["Delayed", "Not Delayed"],

            datasets: [{
                data: [delayed, notDelayed],
                backgroundColor: ["#e58a43", "#3985d6"],
                borderWidth: 0
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "68%",

            plugins: {
                legend: {
                    position: "bottom"
                }
            }
        }
    });
}


function createCategoryChart(categories) {

    const ctx = document.getElementById("categoryChart");

    if (categoryChart) {
        categoryChart.destroy();
    }

    categoryChart = new Chart(ctx, {

        type: "bar",

        data: {
            labels: categories.labels,

            datasets: [{
                label: "Complaints",
                data: categories.values,
                backgroundColor: "#668bd0",
                borderRadius: 5
            }]
        },

        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    beginAtZero: true
                }
            }
        }
    });
}


function updateInsights(data) {

    const categories = data.categories;
    const boroughs = data.boroughs;
    const summary = data.summary;

    if (categories.labels.length > 0) {

        document.getElementById("insightLargestCategory").textContent =
            categories.labels[0];
    }

    if (boroughs.labels.length > 0) {

        document.getElementById("insightLargestBorough").textContent =
            boroughs.labels[0];
    }

    document.getElementById("insightDelayRate").textContent =
        `${Number(summary.delay_rate).toFixed(2)}%`;
}


document.addEventListener("DOMContentLoaded", () => {

    loadAnalytics();

    const refreshButton = document.getElementById("refreshAnalytics");

    refreshButton.addEventListener("click", loadAnalytics);

});
