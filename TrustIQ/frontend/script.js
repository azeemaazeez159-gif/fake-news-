const API_BASE = '';

document.addEventListener('DOMContentLoaded', () => {
    
    // --- Index Page Logic ---
    const checkBtn = document.getElementById('check-btn');
    const newsInput = document.getElementById('news-input');
    const errorMsg = document.getElementById('error-message');
    const resultSection = document.getElementById('result-section');
    const predictionBadge = document.getElementById('prediction-badge');
    const confidenceFill = document.getElementById('confidence-fill');
    const confidenceText = document.getElementById('confidence-text');

    if (checkBtn) {
        checkBtn.addEventListener('click', async () => {
            const text = newsInput.value.trim();
            
            if (!text) {
                errorMsg.classList.remove('hidden');
                return;
            }
            errorMsg.classList.add('hidden');
            resultSection.classList.add('hidden');
            
            // Show loader
            const btnText = checkBtn.querySelector('.btn-text');
            const loader = checkBtn.querySelector('.loader');
            btnText.classList.add('hidden');
            loader.classList.remove('hidden');
            checkBtn.disabled = true;

            try {
                const response = await fetch(`${API_BASE}/predict`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text })
                });

                const data = await response.json();
                
                if (response.ok) {
                    showResult(data.result, data.confidence);
                } else {
                    alert(data.error || 'Something went wrong.');
                }
            } catch (error) {
                alert('Error connecting to the server. Make sure the backend is running.');
            } finally {
                btnText.classList.remove('hidden');
                loader.classList.add('hidden');
                checkBtn.disabled = false;
            }
        });
    }

    function showResult(result, confidence) {
        resultSection.classList.remove('hidden');
        predictionBadge.textContent = result;
        predictionBadge.className = `badge ${result.toLowerCase()}`;
        
        confidenceText.textContent = `${confidence}%`;
        confidenceFill.style.width = `${confidence}%`;
        
        if (result === 'REAL') {
            confidenceFill.style.backgroundColor = 'var(--success)';
        } else {
            confidenceFill.style.backgroundColor = 'var(--danger)';
        }
    }

    // --- Admin Page Logic ---
    const loginBtn = document.getElementById('login-btn');
    const loginSection = document.getElementById('login-section');
    const dashboardSection = document.getElementById('dashboard-section');
    const adminPassword = document.getElementById('admin-password');
    const loginError = document.getElementById('login-error');
    
    if (loginBtn) {
        loginBtn.addEventListener('click', () => {
            if (adminPassword.value === 'admin123') {
                loginSection.classList.add('hidden');
                dashboardSection.classList.remove('hidden');
            } else {
                loginError.classList.remove('hidden');
            }
        });
    }

    const selectFileBtn = document.getElementById('select-file-btn');
    const csvFile = document.getElementById('csv-file');
    const fileNameDisplay = document.getElementById('file-name');
    const retrainBtn = document.getElementById('retrain-btn');
    const retrainResult = document.getElementById('retrain-result');
    const retrainMsg = document.getElementById('retrain-msg');
    const accuracyDisplay = document.getElementById('accuracy-display');

    if (selectFileBtn) {
        selectFileBtn.addEventListener('click', () => csvFile.click());

        csvFile.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                fileNameDisplay.textContent = e.target.files[0].name;
                retrainBtn.disabled = false;
            } else {
                fileNameDisplay.textContent = 'No file selected';
                retrainBtn.disabled = true;
            }
        });

        retrainBtn.addEventListener('click', async () => {
            const file = csvFile.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            // Show loader
            const btnText = retrainBtn.querySelector('.btn-text');
            const loader = retrainBtn.querySelector('.loader');
            btnText.classList.add('hidden');
            loader.classList.remove('hidden');
            retrainBtn.disabled = true;
            retrainResult.classList.add('hidden');

            try {
                const response = await fetch(`${API_BASE}/admin/retrain`, {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                retrainResult.classList.remove('hidden');
                if (response.ok) {
                    retrainMsg.textContent = data.message;
                    retrainMsg.style.color = 'var(--success)';
                    accuracyDisplay.textContent = `New Model Accuracy: ${data.accuracy}%`;
                } else {
                    retrainMsg.textContent = 'Error during retraining';
                    retrainMsg.style.color = 'var(--danger)';
                    accuracyDisplay.textContent = data.error || 'Unknown error occurred.';
                }
            } catch (error) {
                alert('Error connecting to the server.');
            } finally {
                btnText.classList.remove('hidden');
                loader.classList.add('hidden');
                retrainBtn.disabled = false;
            }
        });
    }
});
