                    return "Within range" if len(out) == 0 else f"Out of bounds: {', '.join(out)}"
                    
                batch_df['Applicability Status'] = batch_df[FEATURES].apply(check_row_domain, axis=1)
                
                st.markdown("#### Batch Results:")
                st.dataframe(batch_df, use_container_width=True)
                
                res_csv = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button("💾 Download Results (CSV)", data=res_csv, file_name="batch_predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error processing CSV: {e}")
# -------------------------------------------------------------------------
# TAB 3: Model & Database Information
# -------------------------------------------------------------------------
with tab_about:
    st.markdown("### Model Architecture & Experimental Database")
    st.markdown(f"""
    #### 1. Machine Learning Engine
    * **Algorithm:** {meta['best_model']}
    * **Hyperparameter optimization:** Optuna Bayesian Optimization (100 trials, Tree-structured Parzen Estimator).
    * **Cross-Validation:** 5-fold cross-validation on 80% training data to eliminate data leakage and overfitting.
    * **Evaluation metrics:**
      * $R^2$: {meta['test_metrics']['R2']:.4f}
      * RMSE: {meta['test_metrics']['RMSE']:.2f} kN
      * MAE: {meta['test_metrics']['MAE']:.2f} kN
      * MAPE: {meta['test_metrics']['MAPE']:.2f} %
    #### 2. Experimental Database
    The model was trained on an experimental database of **197 RC deep beams with web openings** compiled from major published experimental studies worldwide.
    Four extreme specimens with height $H = 2000$ mm were systematically excluded based on Bažant's Size Effect Law to prevent leverage distortion.
    
    #### 3. Range of Experimental Database
    """)
    dom_summary = []
    for f in FEATURES:
        dom_summary.append({
            "Feature": f,
            "Description": PARAM_INFO[f][0],
            "Unit": PARAM_INFO[f][2],
            "Min": DOM[f]['min'],
            "Median": DOM[f]['median'],
            "Max": DOM[f]['max']
        })
    st.table(pd.DataFrame(dom_summary))
