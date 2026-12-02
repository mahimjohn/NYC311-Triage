
let complaintTrendChart = null;
let boroughChart = null;

async function loadDashboard(days = "all") {

    try {
        const data = await fetchDashboardData(days);

        updateKPI(data.summary);
        updateTrendChart(data.trends);
        updateBoroughChart(data.boroughs);
        updateCategoryList(data.categories);

    } catch (error) {
        console.error("Dashboard error:", error);

        document.getElementById("categoryList").innerHTML =
            '<p class="empty-state">Unable to load dashboard data.</p>';
    }
}


function updateKPI(summary) {

    document.getElementById("totalComplaints").textContent =
        summary.total_complaints.toLocaleString("en-US");

    document.getElementById("delayedComplaints").textContent =
        summary.delayed_complaints.toLocaleString("en-US");

    document.getElementById("averageResolution").textContent =
        `${summary.average_resolution_days} days`;

    document.getElementById("delayRate").textContent =
        `${summary.delay_rate}%`;
}


function updateTrendChart(trends) {

    const ctx = document.getElementById(
        "complaintTrendChart"
    );

    if (complaintTrendChart) {
        complaintTrendChart.destroy();
    }

    complaintTrendChart = new Chart(ctx, {

        type: "line",

        data: {
            labels: trends.labels,

            datasets: [{
                label: "Complaints",
                data: trends.values,
                borderColor: "#1760c5",
                backgroundColor: "rgba(23, 96, 197, 0.10)",
                fill: true,
                tension: 0.35,
                borderWidth: 2,
                pointRadius: 2,
                pointHoverRadius: 5
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: "#edf1f6"
                    }
                },

                x: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}


function updateBoroughChart(boroughs) {

    const ctx = document.getElementById("boroughChart");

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
                backgroundColor: [
                    "#1760c5",
                    "#21b8c5",
                    "#12b981",
                    "#f5a623",
                    "#8b5cf6",
                    "#a5adbb"
                ],
                borderRadius: 5,
                barThickness: 25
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
                    beginAtZero: true,
                    grid: {
                        color: "#edf1f6"
                    }
                },

                y: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}


function updateCategoryList(categories) {

    const container = document.getElementById("categoryList");

    const maximum = Math.max(...categories.values, 1);

    container.innerHTML = "";

    categories.labels.forEach((label, index) => {

        const value = categories.values[index];
        const percentage = (value / maximum) * 100;

        const item = document.createElement("div");
        item.className = "category-item";

        item.innerHTML = `
            <div class="category-info">
                <span></span>
                <strong></strong>
            </div>

            <div class="category-bar">
                <div class="category-fill"></div>
            </div>
        `;

        item.querySelector(".category-info span").textContent = label;

        item.querySelector(".category-info strong").textContent =
            value.toLocaleString("en-US");

        item.querySelector(".category-fill").style.width =
            `${percentage}%`;

        container.appendChild(item);
    });
}


document.addEventListener("DOMContentLoaded", () => {

    const dateFilter = document.getElementById("dateFilter");

    loadDashboard(dateFilter.value);

    dateFilter.addEventListener("change", () => {
        loadDashboard(dateFilter.value);
    });

});
