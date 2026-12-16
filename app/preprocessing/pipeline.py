import logging
import numpy as np
from pathlib import Path
import argparse
import json
import sys
import rasterio
import pandas as pd

from .config import OUTPUT_DIR, TARGET_CRS, SAMPLE_PARAMS, GWPCA_PARAMS, FEATURES_TO_EXTRACT, SAR_REGISTERED as SAR
from .data_loader import DataLoader
from .spatial_alignment import SpatialAligner
from .sar_processor import SARProcessor
from .feature_extraction import FeatureExtractor
from .standardization import Standardizer
from .gwpca import GWPCAProcessor
from .event_rainfall import get_event_rainfall_table

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "pipeline.log")
    ]
)
logger = logging.getLogger(__name__)

# Raw features to leave out of the association analysis.
# 'aspect' is circular (0 deg == 360 deg), so correlating it directly is misleading.
# Set to [] to include it anyway.
ANALYSIS_EXCLUDE = ["aspect"]


# ----------------------------------------------------------------------
# Small stats helpers (scipy + numpy only, no statsmodels needed)
# ----------------------------------------------------------------------
def _strength(r: float) -> str:
    a = abs(r)
    if np.isnan(a):
        return "undefined"
    if a >= 0.70:
        return "strong"
    if a >= 0.30:
        return "moderate"
    if a >= 0.10:
        return "weak"
    return "negligible"


def _bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted p-values (NaNs are left as NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def _vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R^2_j), regressing each standardized feature on the others."""
    X = X.loc[:, X.nunique() > 1]
    Z = (X - X.mean()) / X.std(ddof=0)
    rows = []
    for c in Z.columns:
        y = Z[c].values
        A = np.column_stack([np.ones(len(Z)), Z.drop(columns=c).values])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        r2 = 1.0 - resid.var() / y.var()
        vif = 1.0 / (1.0 - r2) if r2 < 1.0 else np.inf
        rows.append({"feature": c, "VIF": vif})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


class PreprocessingPipeline:
    """
    Complete Phase 2: Preprocessing and Feature Engineering
    
    Stages:
    1. Data Loading - Load all raw data sources
    2. Spatial Alignment - Reproject and clip to common extent
    3. SAR Processing - Load preprocessed SAR and generate sample points
    4. Feature Extraction - Extract feature values at sample points
    4b. Event rainfall - derived from CHIRPS / GPM IMERG daily series
    5. Save FULL DATASET - Output as CSV (train/test splitting is done in app.training, spatial-block 80:20)
    5b. Raw feature - flood label association analysis (FIGURES ONLY, saved to outputs/phase2/analysis)
    6. OPTIONAL: Standardization and GWPCA (only for model-ready data)
    """
    
    def __init__(self):
        self.data = None
        self.aligned_rasters = None
        self.sample_points = None
        self.sample_labels = None
        self.sample_events = None
        self.X_all = None          # All features
        self.y_all = None          # All labels
        self.coords_all = None     # All coordinates
        self.feature_names = []
        self.raw_feature_names = []
        self.scaler = None
        self.gwpca = None
        self.X_pca = None
        
    def run(self, use_gwpca: bool = False, use_standardization: bool = False,
            run_analysis: bool = True):
        """
        Run the complete preprocessing pipeline
        
        Args:
            use_gwpca: Apply GWPCA (default: False - save original features)
            use_standardization: Apply standardization (default: False)
            run_analysis: Run the raw feature-flood association analysis (default: True)
        """
        
        logger.info("=" * 60)
        logger.info("STARTING PHASE 2: PREPROCESSING PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Output directory: {OUTPUT_DIR}")
        logger.info(f"Use GWPCA: {use_gwpca}")
        logger.info(f"Use standardization: {use_standardization}")
        
        # Stage 1: Data Loading
        self._stage1_load_data()
        
        # Stage 2: Spatial Alignment
        self._stage2_align_data()
        
        # Stage 3: SAR Processing (NO SPLIT - just generate all points)
        self._stage3_process_sar()
        
        # Stage 4: Feature Extraction (EXTRACT FROM ALL POINTS)
        self._stage4_extract_features()
        
        # Stage 4b: Event rainfall derived from CHIRPS / GPM daily series
        self._stage4b_event_rainfall()
        
        self._stage4c_infra()
        
        # Stage 5: Save FULL DATASET as CSV
        self._stage5_save_full_dataset()
        
        # Stage 5b: Raw feature - flood label association analysis
        # (runs on UNSCALED data; failures here never stop the pipeline)
        if run_analysis:
            self._stage5b_feature_analysis()
        
        # Stage 6: OPTIONAL - Standardization (for model-ready data)
        if use_standardization:
            self._stage6_standardize()
        
        # Stage 7: OPTIONAL - GWPCA (for model-ready data)
        if use_gwpca:
            self._stage7_gwpca()
        
        logger.info("=" * 60)
        logger.info("PHASE 2 COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        
        return self
    
    def _stage1_load_data(self):
        """Stage 1: Load all data sources"""
        logger.info("\n--- STAGE 1: Loading Data ---")
        loader = DataLoader()
        self.data = loader.load_all()
        logger.info("Data loading complete")
        
    def _stage2_align_data(self):
        """Stage 2: Spatial alignment of all rasters"""
        logger.info("\n--- STAGE 2: Spatial Alignment ---")
        from .config import TOPOGRAPHIC, HYDROLOGICAL_RASTERS, CLIMATIC_RASTERS, TARGET_RESOLUTION

        # IMPORTANT: use the config FILE PATHS, not self.data (DataLoader already
        # converted those to bare numpy arrays with no transform/CRS attached —
        # you can't reproject an array that's lost its own georeferencing).
        raster_paths = {}
        raster_paths.update(TOPOGRAPHIC)
        raster_paths.update(HYDROLOGICAL_RASTERS)
        raster_paths.update(CLIMATIC_RASTERS)

        boundary_gdf = self.data.get('vector', {}).get('city_boundary')

        aligner = SpatialAligner(TARGET_CRS, resolution=TARGET_RESOLUTION)

        if boundary_gdf is not None and not boundary_gdf.empty:
            logger.info("Aligning rasters to city boundary...")
            self.aligned_rasters = aligner.align_rasters_to_boundary(
                raster_paths, boundary_gdf, buffer=100
            )
            logger.info(f"Aligned to city boundary: {len(self.aligned_rasters)} rasters")
        else:
            raise ValueError("No city boundary found — cannot define a target grid.")


        from .population import build_population_density
        self.aligned_rasters["population_density"] = build_population_density(
            aligner.target_shape, aligner.target_transform, TARGET_CRS
        )
        aligner.save_aligned_rasters(self.aligned_rasters, OUTPUT_DIR)
        self.aligner = aligner  # keep target_transform/shape around for later stages

        logger.info("Spatial alignment complete")

        
    
    def _stage3_process_sar(self):
        """Stage 3: Load preprocessed SAR and generate ALL sample points"""
        logger.info("\n--- STAGE 3: SAR Processing (Generating sample points) ---")
        
        processor = SARProcessor()
        
        sar_data = processor.load_preprocessed_sar()
        
        # Generate flood inventory from your flood maps
        flood_inventory = processor.generate_flood_inventory()
        
        meta = processor.get_sar_metadata()
        logger.info(f"Using SAR metadata: CRS={meta.get('crs')}")
        
        # ===== Read counts from config.py SAMPLE_PARAMS =====
        flood_points = SAMPLE_PARAMS["flood_points"]
        non_flood_points = SAMPLE_PARAMS["non_flood_points"]
        total_samples = flood_points + non_flood_points
        flood_ratio = flood_points / total_samples

        logger.info(f"Sampling from config: {flood_points} flood + {non_flood_points} "
                    f"non-flood = {total_samples} total (ratio={flood_ratio:.2f})")
                
        self.sample_points, self.sample_labels = processor.create_sample_points(
            n_samples=total_samples,
            flood_ratio=flood_ratio,
            sampling_method='stratified',
            barangay_path=Path("./data/boundaries/zamboanga_city_barangays.geojson"),
            barangay_name_field="adm4_name",
            focus_fraction=0.8,
            auto_include_frac=0.05,
            auto_include_min_px=200,
        )
        
        # Store coordinates and events for all points
        self.sample_events = processor.sample_events
        self.coords_all = self.sample_points.copy()
        
        logger.info(f"Generated {len(self.sample_points)} total sample points")
        logger.info(f"  Flood points: {np.sum(self.sample_labels)}")
        logger.info(f"  Non-flood points: {len(self.sample_labels) - np.sum(self.sample_labels)}")
        
        # Save sample points
        gdf = processor.save_sample_points(
            self.sample_points, 
            self.sample_labels, 
            OUTPUT_DIR, 
            meta,
            sample_events=self.sample_events
        )
        
        # Get SAR summary
        sar_summary = processor.get_sar_summary()
        sar_summary.to_csv(OUTPUT_DIR / "sar_summary.csv", index=False)
        
        logger.info("SAR processing complete")

    def _stage4_extract_features(self):
        """Stage 4: Extract features AND create engineered features"""
        logger.info("\n--- STAGE 4: Feature Extraction & Engineering ---")
        
        extractor = FeatureExtractor(self.aligned_rasters)
        
        # Extract features with engineering enabled
        X_all_features = extractor.extract_features_at_points(
            self.sample_points, 
            self.sample_labels,
            create_engineered=True
        )
        X_all_features = extractor.handle_missing_values(X_all_features, 'mean')
        
        # Store all features and labels
        self.X_all = X_all_features
        self.y_all = self.sample_labels
        self.feature_names = list(extractor.feature_names)
        self.raw_feature_names = list(extractor.raw_feature_names)
        
        # Store counts
        self.n_raw_features = len(extractor.raw_feature_names)
        self.n_engineered_features = len(extractor.engineered_feature_names)
        
        # Log feature breakdown
        logger.info(f"Feature extraction complete: {X_all_features.shape}")
        logger.info(f"  Raw features: {self.n_raw_features}")
        logger.info(f"  Engineered features: {self.n_engineered_features}")
        logger.info(f"  Total features: {len(self.feature_names)}")
        
        # Save features with engineered features
        extractor.save_feature_data(
            X_all_features,
            self.sample_labels,
            OUTPUT_DIR,
            coords=self.sample_points,
            dataset_name="features_with_engineering"
        )
        
        # Compute statistics
        stats = extractor.compute_feature_statistics(X_all_features, self.sample_labels)
        stats.to_csv(OUTPUT_DIR / "feature_statistics_engineered.csv", index=False)

    def _stage4b_event_rainfall(self):
        """Stage 4b: add event rainfall derived from the CHIRPS / GPM daily series."""
        logger.info("\n--- STAGE 4b: Event Rainfall (derived from CHIRPS + GPM IMERG) ---")

        if self.sample_events is None:
            logger.warning("No sample events found. Skipping rainfall injection.")
            return

        # Also writes outputs/phase2/event_rainfall_summary.csv (totals, max daily,
        # max 3-day, rain days per product) -- use it for the manuscript tables.
        table = get_event_rainfall_table(save_dir=OUTPUT_DIR)
        logger.info("\n" + table.to_string(index=False))
        mm = dict(zip(table["event"], table["rainfall_mm"]))

        rainfall_arr = np.full(len(self.sample_events), np.nan, dtype=np.float64)
        for ev, val in mm.items():
            mask = self.sample_events == ev
            rainfall_arr[mask] = val
            logger.info(f"  {ev}: rainfall_mm={val:.1f} -> {int(mask.sum())} samples")

        missing = np.isnan(rainfall_arr)
        if missing.all():
            logger.warning("No event rainfall could be derived. Skipping rainfall injection.")
            return
        if missing.any():
            # e.g. uploaded events that have no entry/date in config.FLOOD_EVENTS
            fill = float(np.nanmedian(rainfall_arr))
            logger.warning(f"{int(missing.sum())} samples belong to events without derived rainfall "
                           f"(not in FLOOD_EVENTS); filled with median {fill:.1f} mm")
            rainfall_arr[missing] = fill

        df = pd.DataFrame(self.X_all, columns=self.feature_names)
        df['rainfall_mm'] = rainfall_arr
        self.feature_names.append('rainfall_mm')
        self.X_all = df[self.feature_names].values

        logger.info(f"Added 'rainfall_mm': min={rainfall_arr.min():.1f}, max={rainfall_arr.max():.1f}")


    def _stage4c_infra(self):
        from .infra_features import add_infra_features
        infra = add_infra_features(self.sample_points, self.sample_events,
                                   self.aligner.target_transform)
        self.X_all = np.column_stack([self.X_all, infra.values])
        self.feature_names += list(infra.columns)
        self.raw_feature_names += list(infra.columns)
        self.n_raw_features += infra.shape[1]
        
        
    def _stage5_save_full_dataset(self):
        """Stage 5: Save FULL DATASET with engineered features"""
        logger.info("\n--- STAGE 5: Saving Full Dataset ---")
        
        # Create DataFrame with all features
        df = pd.DataFrame(self.X_all, columns=self.feature_names)
        
        # Add coordinates and labels
        if self.coords_all is not None:
            df['row'] = self.coords_all[:, 0]
            df['col'] = self.coords_all[:, 1]
        
        df['flood_label'] = self.y_all.astype(int)
        df['sample_id'] = range(len(df))
        
        # Reorder columns
        cols = ['sample_id']
        if self.coords_all is not None:
            cols.extend(['row', 'col'])
        cols.extend(self.feature_names)
        cols.append('flood_label')
        
        df = df[cols]
        
        # Save as CSV
        output_path = OUTPUT_DIR / "full_dataset_engineered.csv"
        df.to_csv(output_path, index=False)
        
        logger.info(f"Saved full dataset to: {output_path}")
        logger.info(f"  Shape: {df.shape}")
        logger.info(f"  Samples: {len(df)}")
        logger.info(f"  Features: {len(self.feature_names)}")
        logger.info(f"  Raw features: {self.n_raw_features}")
        logger.info(f"  Engineered features: {self.n_engineered_features}")
        logger.info(f"  Flood samples: {df['flood_label'].sum()}")
        logger.info(f"  Non-flood samples: {len(df) - df['flood_label'].sum()}")
        
        # Also save as NPY
        npy_path = OUTPUT_DIR / "preprocessed"
        npy_path.mkdir(parents=True, exist_ok=True)
        
        np.save(npy_path / "X_all_engineered.npy", self.X_all)
        np.save(npy_path / "y_all_engineered.npy", self.y_all)
        if self.coords_all is not None:
            np.save(npy_path / "coords_all_engineered.npy", self.coords_all)
        
        with open(npy_path / "feature_names_engineered.json", 'w') as f:
            json.dump(self.feature_names, f, indent=2)
        
        # Save summary
        summary = {
            'total_samples': len(self.X_all),
            'n_features': len(self.feature_names),
            'n_raw_features': self.n_raw_features,
            'n_engineered_features': self.n_engineered_features,
            'feature_names': self.feature_names,
            'flood_samples': int(np.sum(self.y_all)),
            'non_flood_samples': int(len(self.y_all) - np.sum(self.y_all)),
            'flood_percentage': float(np.mean(self.y_all) * 100),
        }
        
        with open(npy_path / "dataset_summary_engineered.json", 'w') as f:
            json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Stage 5b: raw feature - flood label association analysis (FIGURES ONLY)
    # ------------------------------------------------------------------
    def _stage5b_feature_analysis(self):
        """
        Stage 5b: Raw-feature statistical analysis. FIGURES ONLY (no CSV files),
        saved to OUTPUT_DIR / 'analysis'. Numeric results are also printed to the log.

        Figures:
          fig01_distributions.png        flood vs non-flood histograms + descriptive stats
          fig02_point_biserial.png       feature vs flood_label correlation
          fig03_boxplots.png             flood vs non-flood boxplots
          fig04_mann_whitney.png         effect size + FDR-adjusted significance
          fig05_spearman_heatmap.png     raw feature redundancy (matrix)
          fig06_spearman_top_pairs.png   most correlated feature pairs
          fig07_vif.png                  multicollinearity
          fig08_event_correlation.png    event-wise correlation (grouped bars)
          fig09_event_heatmap.png        event-wise correlation (heatmap)
        A failure here is logged but never stops the pipeline.
        """
        logger.info("\n--- STAGE 5b: Raw Feature-Flood Association Analysis (figures) ---")
        try:
            self._run_feature_analysis()
        except Exception as e:
            logger.warning(f"Feature analysis failed (pipeline continues): {e}")

    def _run_feature_analysis(self):
        import matplotlib
        matplotlib.use("Agg")  # no display needed on the server
        import matplotlib.pyplot as plt
        from scipy import stats

        out = OUTPUT_DIR / "analysis"
        out.mkdir(parents=True, exist_ok=True)

        FLOOD_C, NON_C = "#d73027", "#4575b4"

        # ---- Build the analysis frame: raw features + label (+ event) ----
        feats = [f for f in self.raw_feature_names
                 if f in self.feature_names and f not in ANALYSIS_EXCLUDE]
        if not feats:
            logger.warning("No raw features available for analysis.")
            return
        excluded = [f for f in self.raw_feature_names if f in ANALYSIS_EXCLUDE]
        if excluded:
            logger.info(f"  Excluded from analysis: {excluded}")

        full = pd.DataFrame(self.X_all, columns=self.feature_names)
        df = full[feats].copy()
        df["flood_label"] = np.asarray(self.y_all).astype(int)
        has_event = self.sample_events is not None and len(self.sample_events) == len(df)
        if has_event:
            df["event"] = np.asarray(self.sample_events).astype(str)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        X = df[feats]
        y = df["flood_label"]
        n_flood, n_non = int((y == 1).sum()), int((y == 0).sum())
        n_feat = len(feats)
        logger.info(f"  Analysis rows: {len(df)} (flood={n_flood}, non-flood={n_non})")
        if n_flood == 0 or n_non == 0:
            logger.warning("Need both classes for analysis; skipping.")
            return
        subtitle = f"n = {len(df):,} (flood {n_flood:,} | non-flood {n_non:,})"

        # ---- plotting helpers ----
        def save(fig, name):
            fig.tight_layout()
            fig.savefig(out / name, dpi=200, bbox_inches="tight")
            plt.close(fig)

        def grid(n, ncols=4, w=3.8, h=3.2):
            ncols = min(ncols, n)
            nrows = int(np.ceil(n / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
            flat = axes.ravel()
            for ax in flat[n:]:
                ax.axis("off")
            return fig, flat[:n]

        def bar_labels(ax, values, fmt="{:+.2f}", pad=0.01):
            """Write each bar's value next to its end."""
            span = max(np.nanmax(np.abs(values)), 1e-9)
            for i, v in enumerate(values):
                if np.isnan(v):
                    continue
                off = pad * span * 5
                ax.text(v + (off if v >= 0 else -off), i, fmt.format(v),
                        va="center", ha="left" if v >= 0 else "right", fontsize=8)

        # ---- stats (kept in memory, logged, never written to CSV) ----
        def pb_corr(frame):
            rows = []
            for f in feats:
                if frame[f].nunique() <= 1:
                    rows.append({"feature": f, "correlation": np.nan, "p_value": np.nan})
                else:
                    r, p = stats.pointbiserialr(frame["flood_label"], frame[f])
                    rows.append({"feature": f, "correlation": r, "p_value": p})
            res = pd.DataFrame(rows)
            res["strength"] = res["correlation"].map(_strength)
            return res

        pb = pb_corr(df)
        pb["p_adj_fdr"] = _bh_adjust(pb["p_value"].values)
        pb = pb.sort_values("correlation", ascending=True).reset_index(drop=True)
        logger.info("\nPOINT-BISERIAL (overall)\n" + pb.to_string(index=False))

        mw_rows = []
        for f in feats:
            if X[f].nunique() <= 1:
                continue
            fl, nf = X.loc[y == 1, f], X.loc[y == 0, f]
            U, p = stats.mannwhitneyu(fl, nf, alternative="two-sided")
            mw_rows.append({
                "feature": f,
                "flood_median": fl.median(),
                "non_flood_median": nf.median(),
                "p_value": p,
                "rank_biserial": 2.0 * U / (len(fl) * len(nf)) - 1.0,
            })
        mw = pd.DataFrame(mw_rows)
        if not mw.empty:
            mw["p_adj_fdr"] = _bh_adjust(mw["p_value"].values)
            mw = mw.sort_values("rank_biserial", ascending=True).reset_index(drop=True)
            logger.info("\nMANN-WHITNEY U\n" + mw.to_string(index=False))

        sp = X.corr(method="spearman")
        pairs = (
            sp.where(np.triu(np.ones(sp.shape, dtype=bool), k=1))
            .stack().rename("spearman").reset_index()
            .rename(columns={"level_0": "a", "level_1": "b"})
        )
        pairs = pairs.reindex(pairs["spearman"].abs().sort_values(ascending=False).index)

        vif = _vif_table(X).sort_values("VIF", ascending=True).reset_index(drop=True)
        logger.info("\nVIF\n" + vif.to_string(index=False))

        ev_table = None
        if has_event:
            parts = []
            for ev, g in df.groupby("event"):
                if g["flood_label"].nunique() < 2:
                    logger.warning(f"  Event '{ev}' has a single class; skipped in event-wise analysis.")
                    continue
                r = pb_corr(g)[["feature", "correlation"]]
                r["event"] = ev
                parts.append(r)
            if parts:
                ev_table = pd.concat(parts).pivot(index="feature", columns="event", values="correlation")
                ev_table = ev_table.reindex(index=[f for f in feats if f in ev_table.index],
                                            columns=sorted(ev_table.columns))
                logger.info("\nPOINT-BISERIAL BY EVENT\n" + ev_table.to_string())

        # =====================================================================
        # FIGURES
        # =====================================================================

        # ---- Fig 01: distributions (flood vs non-flood) + descriptive stats ----
        fig, axs = grid(n_feat)
        for ax, f in zip(axs, feats):
            col = X[f]
            lo, hi = np.percentile(col, [1, 99])
            if lo == hi:
                lo, hi = col.min(), col.max()
            if lo == hi:
                hi = lo + 1.0
            bins = np.linspace(lo, hi, 41)
            for lab, c, name in ((0, NON_C, "Non-flood"), (1, FLOOD_C, "Flood")):
                v = X.loc[y == lab, f]
                v = v[(v >= lo) & (v <= hi)]
                ax.hist(v, bins=bins, density=True, alpha=0.55, color=c, label=name)
                ax.axvline(X.loc[y == lab, f].median(), color=c, lw=1.4, ls="--")
            q1, q3 = col.quantile(0.25), col.quantile(0.75)
            ax.text(0.97, 0.97,
                    f"mean {col.mean():.3g}\nmedian {col.median():.3g}\nstd {col.std():.3g}\n"
                    f"IQR {q3 - q1:.3g}\nmin {col.min():.3g}\nmax {col.max():.3g}",
                    transform=ax.transAxes, va="top", ha="right", fontsize=7,
                    bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
            ax.set_title(f, fontsize=10)
            ax.set_yticks([])
        axs[0].legend(fontsize=8, loc="upper left")
        fig.suptitle(f"Feature distributions: flood vs non-flood (1st-99th percentile shown; "
                     f"dashed = median)\n{subtitle}", fontsize=11, y=1.02)
        save(fig, "fig01_distributions.png")

        # ---- Fig 02: point-biserial correlation ----
        p_ = pb.dropna(subset=["correlation"])
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(p_) + 1.8))
        ax.axvspan(-0.1, 0.1, color="0.85", alpha=0.6, label="negligible (|r| < 0.10)")
        ax.barh(p_["feature"], p_["correlation"],
                color=np.where(p_["correlation"] >= 0, FLOOD_C, NON_C))
        ax.axvline(0, color="k", lw=0.8)
        bar_labels(ax, p_["correlation"].values)
        ax.set_xlabel("Point-biserial correlation with flood_label")
        ax.set_title(f"Feature association with flood occurrence\n{subtitle}", fontsize=11)
        ax.legend(loc="lower right", fontsize=8)
        ax.margins(x=0.15)
        save(fig, "fig02_point_biserial.png")

        # ---- Fig 03: boxplots ----
        fig, axs = grid(n_feat)
        for ax, f in zip(axs, feats):
            bp = ax.boxplot([X.loc[y == 0, f], X.loc[y == 1, f]], showfliers=False,
                            patch_artist=True, widths=0.6)
            for patch, c in zip(bp["boxes"], (NON_C, FLOOD_C)):
                patch.set_facecolor(c)
                patch.set_alpha(0.6)
            for med in bp["medians"]:
                med.set_color("k")
            ax.set_xticks([1, 2])
            ax.set_xticklabels(["Non-flood", "Flood"])
            ax.set_title(f, fontsize=10)
        fig.suptitle(f"Flood vs non-flood distributions (outliers hidden)\n{subtitle}",
                     fontsize=11, y=1.02)
        save(fig, "fig03_boxplots.png")

        # ---- Fig 04: Mann-Whitney U (effect size + significance) ----
        if not mw.empty:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.55 * len(mw) + 2.2), sharey=True)
            ax1.axvspan(-0.1, 0.1, color="0.85", alpha=0.6)
            ax1.barh(mw["feature"], mw["rank_biserial"],
                     color=np.where(mw["rank_biserial"] >= 0, FLOOD_C, NON_C))
            ax1.axvline(0, color="k", lw=0.8)
            bar_labels(ax1, mw["rank_biserial"].values)
            ax1.set_xlabel("Rank-biserial effect size (flood vs non-flood)")
            ax1.set_title("Effect size (grey band = negligible)", fontsize=10)
            ax1.margins(x=0.2)

            neg_log_p = -np.log10(np.maximum(mw["p_adj_fdr"].values, 1e-300))
            ax2.barh(mw["feature"], neg_log_p, color="0.45")
            ax2.axvline(-np.log10(0.05), color="red", ls="--", lw=1, label="p = 0.05")
            ax2.set_xlabel("-log10 (FDR-adjusted p-value), capped at 300")
            ax2.set_title("Statistical significance", fontsize=10)
            ax2.legend(fontsize=8)
            fig.suptitle("Mann-Whitney U test: flood vs non-flood\n"
                         "(with very large n, nearly everything is 'significant': judge by effect size)",
                         fontsize=11, y=1.03)
            save(fig, "fig04_mann_whitney.png")

        # ---- Fig 05: Spearman heatmap ----
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(sp.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(sp)))
        ax.set_yticks(range(len(sp)))
        ax.set_xticklabels(sp.columns, rotation=45, ha="right")
        ax.set_yticklabels(sp.index)
        for i in range(len(sp)):
            for j in range(len(sp)):
                v = sp.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
        ax.set_title("Spearman correlation between raw features")
        save(fig, "fig05_spearman_heatmap.png")

        # ---- Fig 06: top Spearman pairs ----
        top = pairs.head(12).iloc[::-1]
        labels = [f"{a} - {b}" for a, b in zip(top["a"], top["b"])]
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(top) + 1.8))
        ax.barh(labels, top["spearman"],
                color=np.where(top["spearman"] >= 0, FLOOD_C, NON_C))
        for x_ in (-0.7, 0.7):
            ax.axvline(x_, color="k", ls=":", lw=1)
        ax.axvline(0, color="k", lw=0.8)
        bar_labels(ax, top["spearman"].values)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Spearman rho (dotted = |0.70|, strong)")
        ax.set_title("Most correlated feature pairs (redundancy)", fontsize=11)
        save(fig, "fig06_spearman_top_pairs.png")

        # ---- Fig 07: VIF ----
        colors = np.where(vif["VIF"] > 10, "#d73027", np.where(vif["VIF"] > 5, "#fc8d59", "#91bfdb"))
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(vif) + 1.8))
        ax.barh(vif["feature"], vif["VIF"], color=colors)
        ax.axvline(5, color="#fc8d59", ls="--", lw=1, label="VIF = 5")
        ax.axvline(10, color="#d73027", ls="--", lw=1, label="VIF = 10")
        for i, v in enumerate(vif["VIF"]):
            ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
        ax.set_xlabel("Variance inflation factor")
        ax.set_title("Multicollinearity among raw features (VIF)", fontsize=11)
        ax.legend(fontsize=8, loc="lower right")
        ax.margins(x=0.12)
        save(fig, "fig07_vif.png")

        # ---- Fig 08 + 09: event-wise correlation ----
        if ev_table is not None:
            fig, ax = plt.subplots(figsize=(11, 5.5))
            ev_table.plot(kind="bar", ax=ax, width=0.8)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel("Point-biserial correlation with flood_label")
            ax.set_xlabel("")
            ax.set_title("Feature-flood association by event (consistency check)", fontsize=11)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            ax.legend(title="Event", fontsize=8)
            save(fig, "fig08_event_correlation.png")

            vmax = max(0.1, float(np.nanmax(np.abs(ev_table.values))))
            fig, ax = plt.subplots(figsize=(1.6 * len(ev_table.columns) + 3, 0.55 * len(ev_table) + 2))
            im = ax.imshow(ev_table.values, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(ev_table.columns)))
            ax.set_xticklabels(ev_table.columns)
            ax.set_yticks(range(len(ev_table)))
            ax.set_yticklabels(ev_table.index)
            for i in range(ev_table.shape[0]):
                for j in range(ev_table.shape[1]):
                    v = ev_table.values[i, j]
                    ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}",
                            ha="center", va="center", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Point-biserial r")
            ax.set_title("Event-wise correlation with flood_label", fontsize=11)
            save(fig, "fig09_event_heatmap.png")

        logger.info(f"Feature analysis figures saved to: {out}")
            
    def _stage6_standardize(self):
        """Stage 6: OPTIONAL - Standardize features for model-ready data"""
        logger.info("\n--- STAGE 6: Standardization (Optional) ---")

        # Keep an unstandardized copy in memory so we don't destroy X_all
        X_unscaled = self.X_all.copy()

        self.scaler = Standardizer('standard')
        X_scaled = self.scaler.fit_transform(X_unscaled, self.feature_names)

        self.scaler.save_scaler(OUTPUT_DIR)

        # -------- File 1: unscaled engineered dataset (re-save explicitly) --------
        df_raw = pd.DataFrame(X_unscaled, columns=self.feature_names)
        df_raw['flood_label'] = self.y_all.astype(int)
        if self.coords_all is not None:
            df_raw['row'] = self.coords_all[:, 0]
            df_raw['col'] = self.coords_all[:, 1]
        df_raw.to_csv(OUTPUT_DIR / "full_dataset_engineered.csv", index=False)
        logger.info(f"Saved unscaled engineered dataset: full_dataset_engineered.csv  {df_raw.shape}")

        # -------- File 2: standardized engineered dataset -------------------------
        df_scaled = pd.DataFrame(X_scaled, columns=self.feature_names)
        df_scaled['flood_label'] = self.y_all.astype(int)
        if self.coords_all is not None:
            df_scaled['row'] = self.coords_all[:, 0]
            df_scaled['col'] = self.coords_all[:, 1]
        df_scaled.to_csv(OUTPUT_DIR / "full_dataset_engineered_standardized.csv", index=False)
        logger.info(f"Saved standardized engineered dataset: full_dataset_engineered_standardized.csv  {df_scaled.shape}")

        # Only overwrite X_all AFTER both files are written, in case later stages
        # (GWPCA) want to use the scaled version.
        self.X_all = X_scaled

        logger.info("Standardization complete")

        
    def _stage7_gwpca(self):
        """Stage 7: OPTIONAL - Apply GWPCA for dimensionality reduction"""
        logger.info("\n--- STAGE 7: GWPCA (Optional) ---")
        
        if self.coords_all is None:
            logger.warning("No coordinates found. GWPCA requires spatial coordinates.")
            return
        
        logger.info(f"GWPCA input: {self.X_all.shape[0]} samples, {self.X_all.shape[1]} features")
        logger.info(f"Feature names: {self.feature_names}")
        
        # Fit GWPCA on all data
        self.gwpca = GWPCAProcessor(
            self.coords_all, 
            self.X_all, 
            self.feature_names
        )
        self.X_pca, results = self.gwpca.fit()
        
        self.gwpca.save_results(OUTPUT_DIR)
        
        n_components = self.X_pca.shape[1]
        
        # Save PCA-transformed dataset
        df_pca = pd.DataFrame(self.X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
        df_pca['flood_label'] = self.y_all.astype(int)
        if self.coords_all is not None:
            df_pca['row'] = self.coords_all[:, 0]
            df_pca['col'] = self.coords_all[:, 1]
        df_pca.to_csv(OUTPUT_DIR / "full_dataset_pca.csv", index=False)
        
        logger.info(f"GWPCA complete: {n_components} components")
        logger.info(f"Summary: {json.dumps(self.gwpca.get_summary(), indent=2)}")


def main():
    """Run the preprocessing pipeline from command line"""
    parser = argparse.ArgumentParser(description='Run Phase 2 Preprocessing Pipeline')
    parser.add_argument('--gwpca', action='store_true', help='Apply GWPCA')
    parser.add_argument('--standardize', action='store_true', help='Apply standardization')
    parser.add_argument('--no-analysis', action='store_true',
                        help='Skip the raw feature-flood association analysis (Stage 5b)')
    args = parser.parse_args()
    
    pipeline = PreprocessingPipeline()
    pipeline.run(
        use_gwpca=args.gwpca,
        use_standardization=args.standardize,
        run_analysis=not args.no_analysis,
    )


if __name__ == "__main__":
    main()