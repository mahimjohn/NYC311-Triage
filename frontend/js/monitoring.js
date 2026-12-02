
let monitoringTimer = null;


async function checkAPIHealth() {

    const status = document.getElementById("apiStatus");
    const dot = document.getElementById("apiStatusDot");

    try {

        const response = await fetch("/api/health");

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        status.textContent = "Connected";
        dot.classList.add("online");
        dot.classList.remove("offline");

    } catch (error) {

        status.textContent = "Disconnected";
        dot.classList.remove("online");
        dot.classList.add("offline");
    }
}


async function refreshMonitoringDashboard() {

    const status = document.getElementById("monitoringStatus");
    const updated = document.getElementById("lastUpdated");

    status.textContent = "Refreshing...";

    await checkAPIHealth();

    const filter = document.getElementById("dateFilter");

    try {

        await loadDashboard(filter.value);

        updated.textContent = new Date().toLocaleTimeString();

        status.textContent = "Active";

    } catch (error) {

        status.textContent = "Refresh failed";

        console.error("Monitoring refresh failed:", error);
    }
}


document.addEventListener("DOMContentLoaded", () => {

    const refreshButton = document.getElementById("refreshDashboard");

    refreshButton.addEventListener(
        "click",
        refreshMonitoringDashboard
    );

    refreshMonitoringDashboard();

    monitoringTimer = setInterval(
        refreshMonitoringDashboard,
        60000
    );

});
