@echo off
chcp 65001 > nul
echo Starting 18_MerchandiseSales_TS on port 8518...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\18_MerchandiseSales_TS"
streamlit run streamlit_app.py --server.port=8518 --server.headless false
pause
