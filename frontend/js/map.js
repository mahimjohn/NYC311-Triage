
let geoBoroughChart = null;
let geoDelayChart = null;
let complaintMap = null;


async function loadGeospatialData() {

    try {

        const response = await fetch("/api/geospatial");

        if (!response.ok) {
            throw new Error("Unable to load geographic data.");
        }

        const data = await response.json();

        updateGeoKPIs(data);
        updateBoroughChart(data.boroughs);
        updateDelayChart(data.boroughs);
        updateHotspotTable(data.hotspots);
        initializeComplaintMap(data.hotspots);

    } catch (error) {

        console.error("Geographic analysis error:", error);

        document.getElementById("hotspotTableBody").innerHTML =
            `<tr><td colspan="6">${error.message}</td></tr>`;
    }
}


function updateGeoKPIs(data) {

    const quality = data.quality;

    const total = Number(quality["Total records"]);
    const valid = Number(quality["Records with valid NYC coordinates"]);

    const coverage = total > 0
        ? (valid / total) * 100
        : 0;

    document.getElementById("geoTotalRecords").textContent =
        total.toLocaleString("en-US");

    document.getElementById("geoValidCoordinates").textContent =
        valid.toLocaleString("en-US");

    document.getElementById("geoCoverage").textContent =
        `${coverage.toFixed(2)}%`;

    document.getElementById("geoClusterCount").textContent =
        data.hotspots.length.toLocaleString("en-US");
}


function updateBoroughChart(boroughs) {

    const labels = boroughs.map(item => item.borough);
    const values = boroughs.map(item => Number(item.complaint_count));

    const ctx = document.getElementById("geoBoroughChart");

    if (geoBoroughChart) {
        geoBoroughChart.destroy();
    }

    geoBoroughChart = new Chart(ctx, {

        type: "bar",

        data: {
            labels: labels,

            datasets: [{
                label: "Complaints",
                data: values,
                backgroundColor: "#1760c5",
                borderRadius: 5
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
                    beginAtZero: true
                }
            }
        }
    });
}


function updateDelayChart(boroughs) {

    const labels = boroughs.map(item => item.borough);

    const values = boroughs.map(
        item => Number(item.delay_rate_percent)
    );

    const ctx = document.getElementById("geoDelayChart");

    if (geoDelayChart) {
        geoDelayChart.destroy();
    }

    geoDelayChart = new Chart(ctx, {

        type: "bar",

        data: {
            labels: labels,

            datasets: [{
                label: "Delay Rate",
                data: values,
                backgroundColor: "#f5a623",
                borderRadius: 5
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
                    ticks: {
                        callback: value => `${value}%`
                    }
                }
            }
        }
    });
}


function updateHotspotTable(hotspots) {

    const tbody = document.getElementById("hotspotTableBody");

    tbody.innerHTML = "";

    hotspots.forEach(item => {

        const row = document.createElement("tr");

        const values = [
            item.cluster_id,
            item.main_borough,
            Number(item.complaint_count).toLocaleString("en-US"),
            Number(item.delayed_count).toLocaleString("en-US"),
            `${Number(item.delay_rate_percent).toFixed(2)}%`,
            `${Number(item.center_latitude).toFixed(4)}, ${Number(item.center_longitude).toFixed(4)}`
        ];

        values.forEach(value => {

            const cell = document.createElement("td");

            cell.textContent = value;

            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });
}


function initializeComplaintMap(hotspots) {

    if (complaintMap) {
        complaintMap.remove();
    }

    complaintMap = L.map("complaintMap").setView(
        [40.7128, -74.0060],
        10
    );

    L.tileLayer(
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        {
            attribution: "&copy; OpenStreetMap contributors",
            maxZoom: 18
        }
    ).addTo(complaintMap);

    hotspots.forEach(item => {

        const latitude = Number(item.center_latitude);
        const longitude = Number(item.center_longitude);

        if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
            return;
        }

        const marker = L.marker([
            latitude,
            longitude
        ]).addTo(complaintMap);

        marker.bindPopup(`
            <strong>Cluster ${item.cluster_id}</strong><br>
            Borough: ${item.main_borough}<br>
            Complaints: ${Number(item.complaint_count).toLocaleString("en-US")}<br>
            Delayed: ${Number(item.delayed_count).toLocaleString("en-US")}<br>
            Delay rate: ${Number(item.delay_rate_percent).toFixed(2)}%
        `);
    });

    setTimeout(() => {
        complaintMap.invalidateSize();
    }, 200);
}


document.addEventListener("DOMContentLoaded", () => {

    loadGeospatialData();

});
