# Dữ liệu Covid-19 - Our World in Data
Crawl ngày: 2026-03-05 14:41
Nguồn: https://ourworldindata.org/coronavirus
GitHub: https://github.com/owid/covid-19-data

## Danh sách file

| File | Mô tả | Phạm vi |
|------|-------|---------|
| global_cases_deaths_timeseries.csv | Ca nhiễm, tử vong, bệnh viện theo ngày | Toàn cầu |
| global_vaccination_timeseries.csv  | Tiêm chủng vaccine theo ngày | Toàn cầu |
| global_latest_by_country.csv       | Snapshot mới nhất mỗi quốc gia | Toàn cầu |
| vietnam_full_timeseries.csv        | Toàn bộ chỉ số Việt Nam theo ngày | Việt Nam |
| southeast_asia_timeseries.csv      | Dữ liệu 11 nước Đông Nam Á | ĐNA |

## Mô tả cột chính

### Ca nhiễm & Tử vong
| Cột | Ý nghĩa |
|-----|---------|
| total_cases | Tổng ca nhiễm tích lũy |
| new_cases | Ca nhiễm mới trong ngày |
| new_cases_smoothed | Ca nhiễm mới (TB 7 ngày) |
| total_deaths | Tổng tử vong tích lũy |
| new_deaths | Tử vong mới trong ngày |
| *_per_million | Chỉ số trên 1 triệu dân |
| reproduction_rate | Hệ số lây R |
| hosp_patients | Bệnh nhân đang nằm viện |
| icu_patients | Bệnh nhân ICU |
| excess_mortality | Tỷ lệ tử vong vượt mức bình thường |

### Vaccine
| Cột | Ý nghĩa |
|-----|---------|
| total_vaccinations | Tổng số mũi tiêm |
| people_vaccinated | Số người đã tiêm ≥1 mũi |
| people_fully_vaccinated | Số người tiêm đủ liều |
| total_boosters | Tổng mũi nhắc lại (booster) |
| *_per_hundred | Chỉ số trên 100 dân |

### Metadata quốc gia
| Cột | Ý nghĩa |
|-----|---------|
| gdp_per_capita | GDP bình quân đầu người (USD) |
| median_age | Tuổi trung vị |
| human_development_index | Chỉ số HDI |
| hospital_beds_per_thousand | Giường bệnh / 1000 dân |

## Gợi ý phân tích cho bài tập
1. **Time Series Analysis**: Xu hướng ca nhiễm/tử vong theo làn sóng dịch
2. **Correlation Analysis**: Tương quan tỷ lệ vaccine vs tỷ lệ tử vong
3. **Country Comparison**: So sánh các chỉ số giữa Việt Nam và khu vực ĐNA
4. **Regression**: Dự đoán ca nhiễm dựa trên R-number và mật độ dân số
5. **Clustering**: Phân nhóm quốc gia theo đặc điểm dịch bệnh
6. **Heatmap**: Tử vong vượt mức (excess mortality) theo quốc gia và tháng
