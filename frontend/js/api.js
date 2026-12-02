
const API_BASE_URL = "";

async function fetchDashboardData(days = "all") {
    const response = await fetch(
        `${API_BASE_URL}/api/dashboard?days=${days}`
    );

    if (!response.ok) {
        throw new Error("Unable to load dashboard data.");
    }

    return await response.json();
}

async function fetchHealth() {
    const response = await fetch("/api/health");

    if (!response.ok) {
        throw new Error("Backend connection failed.");
    }

    return await response.json();
}
