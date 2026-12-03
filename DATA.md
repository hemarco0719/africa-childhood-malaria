# Private input schema

Input data are not distributed with the public code. Supply a local workbook using `--input`. The unique record key is `id` plus `year`.

The script trims whitespace from headers and preserves the original workbook spellings through the following mapping.

| Workbook header | Analysis name | Meaning |
| --- | --- | --- |
| id | id | Supplied first-level administrative identifier |
| year | year | Calendar year |
| Region | region | Supplied macroregion |
| Infection prevalence (per 100 children) | outcome | Childhood malaria prevalence per 100 children |
| Social inftastructure access | social_access | Social infrastructure accessibility index |
| Economic inftastructure access | economic_access | Economic infrastructure accessibility index |
| Environment inftastructure access | environment_access | Environmental infrastructure accessibility index |
| Gini of social inftastructure access | social_gini | Social access inequality; larger values mean greater inequality |
| Gini of economic inftastructure access | economic_gini | Economic access inequality |
| Gini of environment inftastructure access | environment_gini | Environmental access inequality |
| Runoff | runoff | Supplied runoff covariate |
| Soil moistrue | soil_moisture | Supplied soil-moisture covariate |
| Precipitation | precipitation | Supplied precipitation covariate |
| Heat exposure | heat | Annual-mean UTCI, degrees Celsius |
| Average days of flood | flood_days | Supplied flood-duration covariate |
| Percentage of areas flooded | flood_area | Supplied flooded-area-share covariate |
| Built area | built_area | Supplied built-area covariate |

Other environmental covariates retain their supplied raw units before standardization. No new physical-unit conversion is imposed. Region names follow the four macroregions present in the supplied panel.

Regression coefficients and counterfactual contrasts use prevalence **percentage points**. Figure 2a-c use each ADM1's within-unit historical SD, while Table 1 and Figure 2d use the original pooled sample SD. These two SD definitions are distinct.

