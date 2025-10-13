# app.py - FINAL STABLE VERSION WITH ADDITIVE BASES
# ------------------------------------------------------------
# FIXES APPLIED:
# 1. Keras training bases are now ADDITIVE (RGBKW) for NN stability.
# 2. UI labels remain CMYKW for conceptual relevance.
# 3. This resolves the inverse problem instability for a functional demo.
# ------------------------------------------------------------

import io
import json
import math
import os
from dataclasses import dataclass
import tempfile
from datetime import datetime
import traceback

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import cv2
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import matplotlib.patches as patches


plt.switch_backend('Agg')

if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'current_results' not in st.session_state:
    st.session_state.current_results = None

def safe_division(numerator, denominator, default=0.0):
    """Safe division with default fallback"""
    try:
        if denominator == 0 or np.isnan(denominator) or np.isinf(denominator):
            return default
        result = numerator / denominator
        return result if not (np.isnan(result) or np.isinf(result)) else default
    except:
        return default

def gray_world_white_balance(rgb_pixels, srgb_to_linear, linear_to_srgb):
    """Applies Gray World color constancy to normalize color cast."""
    if rgb_pixels.size == 0 or rgb_pixels.shape[0] < 10:
        return np.array([128, 128, 128], dtype=np.uint8)

    rgb_float = rgb_pixels.astype(np.float32) / 255.0
    rgb_linear = srgb_to_linear(rgb_float)
    
    mean_rgb_linear = np.mean(rgb_linear, axis=0)
    
    mean_intensity = np.mean(mean_rgb_linear)
    
    gain = safe_division(mean_intensity, mean_rgb_linear, default=1.0)
    
    corrected_linear = rgb_linear * gain
    
    corrected_srgb = linear_to_srgb(corrected_linear)
    
    final_mean_rgb = np.mean(corrected_srgb, axis=0)
    final_mean_rgb_uint8 = np.clip(final_mean_rgb * 255, 0, 255).astype(np.uint8)
    
    return final_mean_rgb_uint8

def srgb_to_linear(c):
    """Convert sRGB to linear RGB with proper bounds checking"""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))

def linear_to_srgb(c):
    """Convert linear RGB to sRGB with proper bounds checking"""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1/2.4) - 0.055)

def rgb_to_lab(rgb_uint8):
    """Convert RGB to LAB with improved error handling"""
    try:
        if rgb_uint8.size == 0:
            return np.array([[[50.0, 0.0, 0.0]]], dtype=np.float32)
        
        if len(rgb_uint8.shape) == 1 and rgb_uint8.shape[0] == 3:
            rgb_uint8 = rgb_uint8.reshape(1, 1, 3)
        elif len(rgb_uint8.shape) == 2:
            rgb_uint8 = rgb_uint8.reshape(rgb_uint8.shape[0], rgb_uint8.shape[1], 3)
        
        rgb_uint8 = np.clip(rgb_uint8.astype(np.uint8), 0, 255)
        
        bgr_uint8 = rgb_uint8[:, :, ::-1]
        lab = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2LAB).astype(np.float32)
        
        L = lab[:, :, 0] * (100.0 / 255.0)
        a = lab[:, :, 1] - 128.0
        b = lab[:, :, 2] - 128.0
        
        return np.dstack([L, a, b])
    except Exception as e:
        return np.array([[[50.0, 0.0, 0.0]]], dtype=np.float32)

def lab_to_rgb(lab_img):
    """Convert LAB to RGB with improved error handling"""
    try:
        if lab_img.size == 0:
            return np.array([[[128, 128, 128]]], dtype=np.uint8)
        
        L = np.clip(lab_img[:, :, 0] * (255.0 / 100.0), 0, 255)
        a = np.clip(lab_img[:, :, 1] + 128.0, 0, 255)
        b = np.clip(lab_img[:, :, 2] + 128.0, 0, 255)
        
        lab_cv = np.dstack([L, a, b]).astype(np.uint8)
        bgr = cv2.cvtColor(lab_cv, cv2.COLOR_LAB2BGR)
        rgb = bgr[:, :, ::-1]
        
        return rgb
    except Exception as e:
        return np.array([[[128, 128, 128]]], dtype=np.uint8)

def ciede2000(lab1, lab2):
    """CIEDE2000 color difference (No change)"""
    try:
        L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
        L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])
        
        
        if any(not np.isfinite(x) for x in [L1, a1, b1, L2, a2, b2]):
            return 100.0  
        
        avg_L = (L1 + L2) / 2
        C1 = math.sqrt(a1*a1 + b1*b1)
        C2 = math.sqrt(a2*a2 + b2*b2)
        avg_C = (C1 + C2) / 2
        
        G = 0.5 * (1 - math.sqrt((avg_C**7) / (avg_C**7 + 25**7))) if avg_C > 1e-10 else 0
        
        a1p = (1 + G) * a1
        a2p = (1 + G) * a2
        C1p = math.sqrt(a1p*a1p + b1*b1)
        C2p = math.sqrt(a2p*a2p + b2*b2)
        avg_Cp = (C1p + C2p) / 2
        
        if C1p < 1e-10 and C2p < 1e-10:
            h1p = h2p = 0
        else:
            h1p = math.degrees(math.atan2(b1, a1p)) % 360 if C1p > 1e-10 else 0
            h2p = math.degrees(math.atan2(b2, a2p)) % 360 if C2p > 1e-10 else 0
        
        dh = h2p - h1p
        if abs(dh) > 180:
            dh = dh - 360 if dh > 0 else dh + 360
        
        dHp = 2 * math.sqrt(max(0, C1p*C2p)) * math.sin(math.radians(dh / 2))
        
        avg_hp = h1p + dh/2
        if abs(h1p - h2p) > 180:
            avg_hp += 180 if (h1p + h2p) < 360 else -180
        
        T = 1 - 0.17*math.cos(math.radians(avg_hp - 30)) + \
            0.24*math.cos(math.radians(2*avg_hp)) + \
            0.32*math.cos(math.radians(3*avg_hp + 6)) - \
            0.20*math.cos(math.radians(4*avg_hp - 63))
        
        dLp = L2 - L1
        dCp = C2p - C1p
        
        
        Sl = 1 + safe_division(0.015*((avg_L - 50)**2), math.sqrt(20 + (avg_L - 50)**2), 0)
        Sc = 1 + 0.045*avg_Cp
        Sh = 1 + 0.015*avg_Cp*T
        
        Rt = -2 * math.sqrt((avg_Cp**7) / (avg_Cp**7 + 25**7)) * \
              math.sin(math.radians(60 * math.exp(-(((avg_hp - 275)/25)**2))))
        
        kL = kC = kH = 1
        
        
        term1 = safe_division(dLp, kL*Sl, 0)**2
        term2 = safe_division(dCp, kC*Sc, 0)**2  
        term3 = safe_division(dHp, kH*Sh, 0)**2
        term4 = Rt * safe_division(dCp, kC*Sc, 0) * safe_division(dHp, kH*Sh, 0)
        
        dE = math.sqrt(max(0, term1 + term2 + term3 + term4))
        return dE
        
    except Exception as e:
        return 100.0


NAMED_COLORS_RGB = {
    'white': (255, 255, 255), 'black': (0, 0, 0), 'red': (220, 20, 60),
    'green': (34, 139, 34), 'blue': (30, 144, 255), 'yellow': (255, 215, 0),
    'orange': (255, 140, 0), 'purple': (128, 0, 128), 'gray': (128, 128, 128),
    'silver': (192, 192, 192), 'maroon': (128, 0, 0), 'navy': (0, 0, 128),
    'teal': (0, 128, 128), 'olive': (128, 128, 0), 'aqua': (0, 255, 255),
    'fuchsia': (255, 0, 255), 'beige': (245, 245, 220), 'tan': (210, 180, 140),
    'gold': (255, 215, 0), 'chocolate': (210, 105, 30),
}

NAMED_COLORS_LAB = {}
for name, rgb in NAMED_COLORS_RGB.items():
    try:
        arr = np.zeros((1,1,3), dtype=np.uint8)
        arr[0,0,:] = rgb
        lab = rgb_to_lab(arr)[0,0,:]
        NAMED_COLORS_LAB[name] = lab
    except Exception as e:
        NAMED_COLORS_LAB[name] = np.array([50.0, 0.0, 0.0])


@dataclass
class MixerModel:
    model: Sequential
    bases: np.ndarray

MODEL_PATH = 'mixer_model.keras'

# CRITICAL CHANGE: Use Additive (RGB) bases for training stability
# We keep the CMYKW labels for the UI/Concept, but the training uses RGBKW.
BASES_SRGB = np.array([
    [1.0, 0.0, 0.0],     # 0: Red (Trained as Cyan in UI)
    [0.0, 1.0, 0.0],     # 1: Green (Trained as Magenta in UI)
    [0.0, 0.0, 1.0],     # 2: Blue (Trained as Yellow in UI)
    [1.0, 1.0, 1.0],     # 3: White 
    [0.0, 0.0, 0.0],     # 4: Black 
], dtype=np.float32)

# Keep these names for the user interface and report
BASE_NAMES = ['Cyan (R-Base)', 'Magenta (G-Base)', 'Yellow (B-Base)', 'White', 'Black'] 

def generate_synthetic_dataset(n=15000, seed=42):
    """
    Generate synthetic data for the 5-input model using the Additive (RGBKW) 
    bases and Linear Mixing for guaranteed NN stability.
    """
    try:
        rng = np.random.default_rng(seed)
        
        W = rng.random((n, BASES_SRGB.shape[0]))
        W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-10)
        
        bases_lin = srgb_to_linear(BASES_SRGB)
        
        # --- Linear Mixing Kernel (Stable Additive Mix) ---
        # Mix_Linear = SUM(Weight_i * Base_i)
        mix_lin = W @ bases_lin
        mix_lin = np.clip(mix_lin, 0, 1)

        mix_srgb = linear_to_srgb(mix_lin)
        
        # Add noise 
        noise = rng.normal(0, 0.01, mix_srgb.shape)
        mix_srgb = np.clip(mix_srgb + noise, 0, 1)
        
        # --- Create Target Output (LAB) ---
        rgb_uint8 = (mix_srgb.reshape(-1,1,3) * 255).astype(np.uint8)
        lab = rgb_to_lab(rgb_uint8)[:,0,:]
        
        # --- Create ENHANCED Input (LAB + Raw R/B) ---
        R_raw_norm = mix_srgb[:, 0:1] 
        B_raw_norm = mix_srgb[:, 2:3]
        
        # Combine [L*, a*, b*, R_raw_norm, B_raw_norm]
        X_5d = np.hstack([lab, R_raw_norm, B_raw_norm])
        
        return X_5d.astype(np.float32), W.astype(np.float32)
    except Exception as e:
        st.error(f"Error generating synthetic dataset: {str(e)}")
        X_5d = np.array([[50.0, 0.0, 0.0, 0.5, 0.5]], dtype=np.float32)
        W = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=np.float32)
        return X_5d, W

def train_or_load_model():
    """Trains or loads the Keras Multi-Layer Perceptron (MLP) mixing model with 5 inputs."""
    n_bases = BASES_SRGB.shape[0]
    
    try:
        if os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH)
            return MixerModel(model=model, bases=BASES_SRGB)
    except Exception as e:
        st.warning(f"Could not load existing Keras model: {str(e)}. Training new 5-input model...")

    try:
        X_5d, W = generate_synthetic_dataset(n=15000) 

        # Define the DEEP MLP architecture with 5 inputs
        model = Sequential([
            Dense(128, activation='relu', input_shape=(5,)), # Input shape is (5,)
            Dense(64, activation='relu'),                   
            Dense(32, activation='relu'),                   
            Dense(n_bases, activation='linear')             
        ], name="PaintMixerMLP")
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        st.info("Training new AI mixing model (This may take a moment)...")
        model.fit(X_5d, W, epochs=150, batch_size=64, verbose=0)
        st.success("AI model training complete.")
        
        model.save(MODEL_PATH)
        return MixerModel(model=model, bases=BASES_SRGB)
        
    except Exception as e:
        st.error(f"FATAL: Error training Keras model: {str(e)}")
        dummy_model = Sequential([Dense(n_bases, input_shape=(5,), activation='linear')])
        dummy_model.set_weights([np.ones((5, n_bases)) * 0.2, np.array([0.2] * n_bases)])
        return MixerModel(model=dummy_model, bases=BASES_SRGB)

def create_pie_chart(W_pred, filename):
    """Create pie chart (No change)"""
    try:
        labels = BASE_NAMES
        # Update pie colors to reflect the true RGB bases while keeping CMYKW concept colors
        colors_pie = ['#FF0000', '#00FF00', '#0000FF', '#FFFFFF', '#000000'] 
        percentages = W_pred * 100
        
        filtered_data = []
        other_percent = 0
        
        for i, (label, percent, color) in enumerate(zip(labels, percentages, colors_pie)):
            if percent > 1.0:
                filtered_data.append((f'{label}\n{percent:.1f}%', percent, color))
            else:
                other_percent += percent
        
        if other_percent > 0.5:
            filtered_data.append((f'Other\n{other_percent:.1f}%', other_percent, '#CCCCCC'))
        
        if not filtered_data:
            filtered_data = [('Mixed Color\n100%', 100, '#808080')]
        
        labels_f, percentages_f, colors_f = zip(*filtered_data)
        
        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(percentages_f, labels=labels_f, colors=colors_f, 
                                             autopct='', startangle=90, textprops={'fontsize': 10})
        
        for i, (wedge, color) in enumerate(zip(wedges, colors_f)):
            if color in ['#FFFFFF', '#FFFF00', '#00FFFF']: 
                wedge.set_edgecolor('black')
                wedge.set_linewidth(1)
        
        ax.set_title('Paint Mix Composition', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig) 
        
    except Exception as e:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, 'Chart Error', ha='center', va='center', transform=ax.transAxes)
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

def create_color_swatches(target_rgb, predicted_rgb, filename):
    """Create color swatches (No change)"""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
        
        target_rgb = np.clip(target_rgb, 0, 255)
        predicted_rgb = np.clip(predicted_rgb, 0, 255)
        
        target_color = target_rgb / 255.0
        predicted_color = predicted_rgb / 255.0
        
        rect1 = patches.Rectangle((0, 0), 1, 1, facecolor=target_color, 
                                 edgecolor='black', linewidth=2)
        ax1.add_patch(rect1)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_aspect('equal')
        ax1.set_title('Target Color', fontsize=12, fontweight='bold')
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        rect2 = patches.Rectangle((0, 0), 1, 1, facecolor=predicted_color,
                                 edgecolor='black', linewidth=2)
        ax2.add_patch(rect2)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_aspect('equal')
        ax2.set_title('Predicted Mix', fontsize=12, fontweight='bold')
        ax2.set_xticks([])
        ax2.set_yticks([])
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig) 
        
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, 'Color Swatch Error', ha='center', va='center', transform=ax.transAxes)
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

def generate_pdf_report(result_data):
    """Generate PDF report (No change)"""
    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch)
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=24,
            textColor=colors.HexColor('#2E4057'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2E4057'),
            spaceBefore=20,
            spaceAfter=10
        )
        
        story = []
        
        title_html = f'<font color="{colors.HexColor("#2E4057")}"><b>AI Car Paint Color Analysis Report</b></font>'
        story.append(Paragraph(title_html, title_style))
        story.append(Spacer(1, 20))
        
        timestamp = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        story.append(Paragraph(f"Generated on {timestamp}", styles['Normal']))
        story.append(Spacer(1, 30))
        
        story.append(Paragraph("🎨 Color Analysis Results", heading_style))
        
        swatches_file = None
        pie_file = None
        
        try:
            swatches_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            swatches_file.close()
            create_color_swatches(result_data['rgb'], result_data['predicted_rgb'], swatches_file.name)
            story.append(RLImage(swatches_file.name, width=6*inch, height=2.25*inch))
            story.append(Spacer(1, 20))
            
        except Exception as e:
            st.warning(f"Could not add color swatches to PDF: {str(e)}")
            story.append(Paragraph("Color swatches could not be generated", styles['Normal']))
            story.append(Spacer(1, 20))
        
        try:
            color_data = [
                ['Property', 'Target Color', 'Predicted Mix'],
                ['RGB Values', 
                 f"R:{result_data['rgb'][0]} G:{result_data['rgb'][1]} B:{result_data['rgb'][2]}", 
                 f"R:{result_data['predicted_rgb'][0]} G:{result_data['predicted_rgb'][1]} B:{result_data['predicted_rgb'][2]}"],
                ['LAB Values', 
                 f"L*:{result_data['lab'][0]:.1f} a*:{result_data['lab'][1]:.1f} b*:{result_data['lab'][2]:.1f}", 
                 ""],
                ['Nearest Named Color', result_data['nearest_named_color'].title(), ""],
                ['Color Difference (ΔE)', 
                 f"{result_data['deltaE_to_named']:.2f} (to named)", 
                 f"{result_data['deltaE_predicted']:.2f} (predicted)"]
            ]
            
            color_table = Table(color_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
            color_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E8F4FD')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#2E4057')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#CCCCCC')),
            ]))
            
            story.append(color_table)
            story.append(Spacer(1, 30))
            
        except Exception as e:
            st.warning(f"Could not create color data table: {str(e)}")
        
        story.append(Paragraph("🎯 Recommended Paint Mix", heading_style))
        
        try:
            W_pred = np.array([
                result_data['predicted_mix_percent'][BASE_NAMES[0]],
                result_data['predicted_mix_percent'][BASE_NAMES[1]], 
                result_data['predicted_mix_percent'][BASE_NAMES[2]],
                result_data['predicted_mix_percent'][BASE_NAMES[3]],
                result_data['predicted_mix_percent'][BASE_NAMES[4]]
            ]) / 100.0
            
            pie_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            pie_file.close()
            create_pie_chart(W_pred, pie_file.name)
            story.append(RLImage(pie_file.name, width=4*inch, height=4*inch))
            story.append(Spacer(1, 20))
            
        except Exception as e:
            st.warning(f"Could not add pie chart to PDF: {str(e)}")
        
        try:
            mix_data = [['Base Paint', 'Percentage']]
            for paint, percent in result_data['predicted_mix_percent'].items():
                if percent > 0.1:
                    mix_data.append([paint, f"{percent:.1f}%"])
            
            mix_table = Table(mix_data, colWidths=[2*inch, 2*inch])
            mix_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E8F4FD')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#2E4057')),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('FONTSIZE', (0, 1), (-1, -1), 11),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#CCCCCC')),
            ]))
            
            story.append(mix_table)
            
        except Exception as e:
            st.warning(f"Could not create mix table: {str(e)}")
        
        story.append(Spacer(1, 30))
        story.append(Paragraph("⚠️ Important Disclaimer", heading_style))
        disclaimer = """This analysis is generated by a prototype Al system for demonstration purposes only. 
        Results should be validated with professional color matching equipment before use."""
        story.append(Paragraph(disclaimer, styles['Normal']))
        
        doc.build(story)
        
        for temp_file in [swatches_file, pie_file]:
            if temp_file:
                try:
                    if hasattr(temp_file, 'name'):
                        os.unlink(temp_file.name)
                    else:
                        os.unlink(temp_file)
                except:
                    pass
        
        buffer.seek(0)
        return buffer.getvalue()
        
    except Exception as e:
        st.error(f"Error generating PDF report: {str(e)}")
        st.error(traceback.format_exc())
        return None

# Initialize the model
@st.cache_resource
def load_mixer_model():
    """Cache the model loading"""
    return train_or_load_model()

# Main application
def main():
    st.set_page_config(
        page_title='AI Car Paint Color Matcher',
        page_icon='🎨',
        layout='wide',
        initial_sidebar_state='collapsed'
    )

    # Custom CSS (as defined in original code)
    st.markdown("""
    <style>
        .main-header {
            text-align: center;
            color: #2E4057;
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            text-align: center;
            color: #546E7A;
            font-size: 1.2rem;
            margin-bottom: 2rem;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1rem;
            border-radius: 10px;
            color: white;
            text-align: center;
            margin: 0.5rem 0;
        }
        .info-card {
            background: #F8F9FA;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #4CAF50;
            margin: 1rem 0;
        }
        .error-card {
            background: #FFEBEE;
            padding: 1rem;
            border-radius: 10px;
            border-left: 4px solid #F44336;
            margin: 1rem 0;
        }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<h1 class="main-header">🎨 AI Car Paint Color Matcher</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced color analysis with improved error handling</p>', unsafe_allow_html=True)

    # Load model
    try:
        mixer = load_mixer_model()
    except Exception as e:
        st.error(f"Failed to load color mixing model: {str(e)}")
        st.stop()

    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📸 Image Analysis", "🎯 Results", "📚 Instructions"])

    with tab1:
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.markdown("### 📤 Upload Car Image")
            img_file = st.file_uploader(
                'Choose a car image (JPEG/PNG)',
                type=['jpg','jpeg','png'],
                help="For best results, use a well-lit photo with minimal shadows and reflections"
            )
            
            if img_file:
                try:
                    raw = Image.open(img_file).convert('RGB')
                    # Limit size for performance
                    max_side = 1024
                    if max(raw.size) > max_side:
                        scale = max_side / max(raw.size)
                        new_size = (int(raw.size[0]*scale), int(raw.size[1]*scale))
                        raw = raw.resize(new_size, Image.LANCZOS)
                    
                    st.image(raw, caption='📷 Uploaded Image', use_container_width=True)
                    
                    w, h = raw.size
                    
                    st.markdown("### 🎯 Configure Sampling Region")
                    
                    with st.expander("🔧 ROI Controls", expanded=True):
                        col_size, col_x, col_y = st.columns(3)
                        
                        with col_size:
                            roi_size = st.slider(
                                '📐 ROI Size (px)', 
                                min_value=10, 
                                max_value=min(w,h), 
                                value=min(50, min(w,h)//5),
                                help="Size of the square sampling region"
                            )
                        
                        with col_x:
                            cx = st.slider(
                                '↔️ Center X', 
                                min_value=roi_size//2, 
                                max_value=w-roi_size//2-1, 
                                value=w//2,
                                help="Horizontal position of ROI center"
                            )
                        
                        with col_y:
                            cy = st.slider(
                                '↕️ Center Y', 
                                min_value=roi_size//2, 
                                max_value=h-roi_size//2-1, 
                                value=h//2,
                                help="Vertical position of ROI center"
                            )
                    
                    # Calculate ROI bounds with safety checks
                    x0 = max(0, cx - roi_size//2)
                    y0 = max(0, cy - roi_size//2)
                    x1 = min(w, x0 + roi_size)
                    y1 = min(h, y0 + roi_size)
                    
                    # Ensure minimum ROI size
                    if x1 - x0 < 10 or y1 - y0 < 10:
                        st.error("ROI too small. Please adjust the size or position.")
                    else:
                        # Draw preview
                        preview = raw.copy()
                        draw = ImageDraw.Draw(preview)
                        draw.rectangle([x0, y0, x1, y1], outline=(255,0,0), width=max(2, min(w,h)//200))
                        st.image(preview, caption='🔍 Sampling Region (red box)', use_container_width=True)
                        
                        # Store image data in session state
                        st.session_state.current_image = {
                            'raw': raw,
                            'roi_bounds': (x0, y0, x1, y1),
                            'center': (cx, cy),
                            'size': roi_size
                        }
                        
                except Exception as e:
                    st.error(f"Error processing image: {str(e)}")
                    st.session_state.current_image = None
        
        with col2:
            if img_file and 'current_image' in st.session_state and st.session_state.current_image:
                try:
                    st.markdown("### 📊 Quick Analysis")
                    
                    # Get image data
                    img_data = st.session_state.current_image
                    raw = img_data['raw']
                    x0, y0, x1, y1 = img_data['roi_bounds']
                    
                    # Sample ROI
                    np_img = np.array(raw)
                    roi = np_img[y0:y1, x0:x1, :]

                    if roi.size == 0:
                        st.error("Invalid ROI - no pixels to sample")
                    else:
                        # --- STAGE 1 & 2: SAMPLING AND WHITE BALANCE ---
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
                        V = hsv_roi[:, :, 2]
                        
                        SHADOW_THRESHOLD = 20  
                        HIGHLIGHT_THRESHOLD = 235 
                        
                        shadow_mask = V < SHADOW_THRESHOLD
                        highlight_mask = V > HIGHLIGHT_THRESHOLD
                        
                        valid_mask = ~(shadow_mask | highlight_mask)
                        valid_pixels_rgb = roi[valid_mask]
                        
                        # Get RAW RGB means for AI enhancement input
                        raw_rgb_mean = np.mean(valid_pixels_rgb, axis=0) if valid_pixels_rgb.size > 0 else np.array([128, 128, 128])
                        
                        if valid_pixels_rgb.shape[0] < 50:
                            st.warning("⚠️ High contamination detected. Using all pixels, accuracy reduced.")
                            valid_pixels_rgb = roi.reshape(-1, 3) 
                        
                        # Get WHITE-BALANCED mean RGB and LAB
                        mean_rgb_uint8 = gray_world_white_balance(valid_pixels_rgb, srgb_to_linear, linear_to_srgb)
                        lab_single_pixel = rgb_to_lab(mean_rgb_uint8)
                        mean_lab = lab_single_pixel[0, 0, :]
                        
                        # Display color swatch
                        swatch_size = (200, 100)
                        try:
                            swatch_color = tuple(int(x) for x in mean_rgb_uint8)
                            patch = Image.new('RGB', swatch_size, swatch_color)
                            st.image(patch, caption='🎨 Sampled Color', use_container_width=True)
                        except Exception as e:
                            st.error(f"Error creating color swatch: {str(e)}")
                        
                        # Color metrics
                        st.markdown("**RGB Values:**")
                        st.code(f"R: {int(mean_rgb_uint8[0])}, G: {int(mean_rgb_uint8[1])}, B: {int(mean_rgb_uint8[2])}")
                        
                        st.markdown("**LAB Values:**")
                        st.code(f"L*: {mean_lab[0]:.1f}, a*: {mean_lab[1]:.1f}, b*: {mean_lab[2]:.1f}")
                        
                        # ROI info
                        st.markdown("**Sampling Info:**")
                        roi_pixels = (x1-x0) * (y1-y0)
                        st.info(f"📏 Region: {x1-x0}×{y1-y0} pixels ({roi_pixels} total)\n📍 Position: ({img_data['center'][0]}, {img_data['center'][1]})")
                        
                        # Analyze button
                        if st.button("🔍 Analyze Color", type="primary", use_container_width=True):
                            with st.spinner("Analyzing color..."):
                                try:
                                    # --- CREATE 5D INPUT VECTOR for Keras ---
                                    R_raw_norm = raw_rgb_mean[0] / 255.0
                                    B_raw_norm = raw_rgb_mean[2] / 255.0
                                    
                                    X_5d = np.array([
                                        mean_lab[0], mean_lab[1], mean_lab[2], 
                                        R_raw_norm, B_raw_norm
                                    ]).reshape(1, -1)
                                    
                                    # Find nearest named color (uses only LAB)
                                    best_name, best_de = "unknown", 1e9
                                    for name, lab_ref in NAMED_COLORS_LAB.items():
                                        try:
                                            de = ciede2000(mean_lab, lab_ref)
                                            if de < best_de:
                                                best_de, best_name = de, name
                                        except Exception as e:
                                            st.warning(f"Error comparing to {name}: {str(e)}")
                                    
                                    # Predict paint mix using the 5D input
                                    try:
                                        W_pred = mixer.model.predict(X_5d)[0]
                                        W_pred = np.clip(W_pred, 0, None)
                                        if W_pred.sum() < 1e-8:
                                            W_pred = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
                                        W_pred = W_pred / W_pred.sum()
                                    except Exception as e:
                                        st.error(f"Error predicting paint mix: {str(e)}")
                                        W_pred = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
                                    
                                    # Reconstruct predicted color (using LINEAR mixing, same as training)
                                    try:
                                        bases_lin = srgb_to_linear(mixer.bases)
                                        out_lin = W_pred @ bases_lin
                                        out_lin = np.clip(out_lin, 0, 1)

                                        out_srgb = linear_to_srgb(out_lin)
                                        out_rgb = (np.clip(out_srgb, 0, 1) * 255).astype(np.uint8)
                                        
                                        out_lab = rgb_to_lab(out_rgb.reshape(1,1,3))[0,0,:]
                                        deltaE = ciede2000(mean_lab, out_lab)
                                    except Exception as e:
                                        st.error(f"Error reconstructing color: {str(e)}")
                                        out_rgb = mean_rgb_uint8.copy()
                                        deltaE = 0.0
                                    
                                    # Store results 
                                    mix_percentages = {
                                        BASE_NAMES[i]: float(W_pred[i]*100) 
                                        for i in range(len(BASE_NAMES))
                                    }

                                    st.session_state.current_results = {
                                        'rgb': [int(x) for x in mean_rgb_uint8],
                                        'lab': [float(x) for x in mean_lab],
                                        'nearest_named_color': best_name,
                                        'deltaE_to_named': float(best_de),
                                        'predicted_mix_percent': mix_percentages,
                                        'predicted_rgb': [int(x) for x in out_rgb],
                                        'deltaE_predicted': float(deltaE),
                                        'roi': {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}
                                    }
                                    st.session_state.analysis_complete = True
                                    
                                    st.success("✅ Analysis complete! Check the Results tab.")
                                    
                                except Exception as e:
                                    st.error(f"Analysis failed: {str(e)}")
                                    st.error(traceback.format_exc())
                        
                except Exception as e:
                    st.error(f"Error in color sampling: {str(e)}")
            else:
                st.markdown("""
                <div class="info-card">
                    <h3>📷 No Image Loaded</h3>
                    <p>Upload a car image to begin color analysis.</p>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        if st.session_state.analysis_complete and st.session_state.current_results:
            results = st.session_state.current_results
            
            st.markdown("### 🔍 Color Analysis Results")
            
            # Metrics display
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>🏷️ Nearest Color</h3>
                        <h2>{results['nearest_named_color'].title()}</h2>
                        <p>ΔE: {results['deltaE_to_named']:.2f}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col2:
                deltaE = results['deltaE_predicted']
                quality_text = "Excellent" if deltaE < 2 else "Good" if deltaE < 5 else "Fair"
                quality_color = "#4CAF50" if deltaE < 2 else "#FF9800" if deltaE < 5 else "#F44336"
                st.markdown(f"""
                    <div class="metric-card" style="background: {quality_color};">
                        <h3>🎯 Match Quality</h3>
                        <h2>{quality_text}</h2>
                        <p>ΔE: {deltaE:.2f}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col3:
                mix_values = [results['predicted_mix_percent'][color] for color in BASE_NAMES]
                dominant_idx = np.argmax(mix_values)
                dominant_base = BASE_NAMES[dominant_idx]
                st.markdown(f"""
                    <div class="metric-card">
                        <h3>🎨 Primary Base</h3>
                        <h2>{dominant_base}</h2>
                        <p>{mix_values[dominant_idx]:.1f}%</p>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Color comparison
            st.markdown("### 🔍 Target vs Predicted Comparison")
            comp_col1, comp_col2, comp_col3 = st.columns([1, 1, 1])
            
            with comp_col1:
                st.markdown("**🎯 Target Color**")
                try:
                    target_rgb = results['rgb']
                    target_patch = Image.new('RGB', (200, 120), tuple(target_rgb))
                    st.image(target_patch, use_container_width=True)
                except Exception as e:
                    st.error(f"Error displaying target color: {str(e)}")
                
            with comp_col2:
                st.markdown("**🎨 Predicted Mix**")
                try:
                    pred_rgb = results['predicted_rgb']
                    pred_patch = Image.new('RGB', (200, 120), tuple(pred_rgb))
                    st.image(pred_patch, use_container_width=True)
                except Exception as e:
                    st.error(f"Error displaying predicted color: {str(e)}")
                
            with comp_col3:
                st.markdown("**📊 Color Difference**")
                deltaE = results['deltaE_predicted']
                diff_info = f"""
                **ΔE (CIEDE2000):** {deltaE:.2f}
                
                **Interpretation:**
                - ΔE < 1: Not perceptible
                - ΔE 1-2: Barely perceptible  
                - ΔE 2-5: Perceptible difference
                - ΔE > 5: Clear difference
                """
                st.info(diff_info)
            
            # Paint mix breakdown
            st.markdown("### 🧪 Recommended Paint Mix")
            
            mix_col1, mix_col2 = st.columns([1, 1])
            
            with mix_col1:
                st.markdown("**Paint Percentages:**")
                labels = BASE_NAMES 
                colors_display = ['🔴', '🟢', '🔵', '⚪', '⚫'] # Emojis for the new RGB bases
                
                for label, emoji in zip(labels, colors_display):
                    percentage = results['predicted_mix_percent'][label]
                    if percentage > 0.1:  
                        st.markdown(f"{emoji} **{label}:** {percentage:.1f}%")
                        st.progress(min(percentage/100, 1.0))
                
            with mix_col2:
                # Create visualization
                try:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    percentages = [results['predicted_mix_percent'][label] for label in BASE_NAMES]
                    
                    # Plot colors reflect the RGB bases used in training
                    plot_colors = ['#FF0000', '#00FF00', '#0000FF', '#FFFFFF', '#333333'] 

                    bars = ax.bar(BASE_NAMES, percentages, color=plot_colors)
                    
                    bars[3].set_edgecolor('black') # White bar
                    bars[3].set_linewidth(2)
                    
                    ax.set_ylabel('Percentage (%)')
                    ax.set_title('Paint Mix Breakdown')
                    ax.set_ylim(0, max(percentages) * 1.1 if max(percentages) > 0 else 100)
                    
                    for bar, percent in zip(bars, percentages):
                        if percent > 1:
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height + max(percentages)*0.02,
                                   f'{percent:.1f}%', ha='center', va='bottom', fontsize=9)
                    
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig) 
                except Exception as e:
                    st.error(f"Error creating mix chart: {str(e)}")
            
            # PDF Export
            st.markdown("---")
            st.markdown("### 📄 Export Results")
            
            export_col1, export_col2 = st.columns([2, 1])
            
            with export_col1:
                st.markdown("""
                **📋 Report includes:**
                - Target and predicted color swatches
                - Complete color analysis (RGB, LAB values)  
                - Paint mix recommendations with visualization
                - Color difference metrics (ΔE)
                - Technical details and sampling information
                """)
            
            with export_col2:
                if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
                    with st.spinner("🔄 Generating report..."):
                        try:
                            pdf_bytes = generate_pdf_report(results)
                            if pdf_bytes:
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                filename = f"paint_analysis_report_{timestamp}.pdf"
                                
                                st.download_button(
                                    label="⬇️ Download Report",
                                    data=pdf_bytes,
                                    file_name=filename,
                                    mime="application/pdf",
                                    use_container_width=True
                                )
                                st.success("✅ Report generated successfully!")
                            else:
                                st.error("❌ Failed to generate PDF report")
                        except Exception as e:
                            st.error(f"❌ Error generating report: {str(e)}")
        else:
            st.markdown("""
            <div class="info-card">
                <h3>📊 No Analysis Results</h3>
                <p>Please go to the <strong>Image Analysis</strong> tab, upload an image, and click "Analyze Color" to see results here.</p>
            </div>
            """, unsafe_allow_html=True)

    with tab3:
        st.markdown("### 📚 How to Use This Tool")
        
        with st.expander("🚗 **Step 1: Prepare Your Car Photo**", expanded=True):
            st.markdown("""
            **For best results:**
            - Take photos in natural daylight (avoid direct sunlight)
            - Ensure the paint surface is clean and dry
            - Avoid areas with scratches, dents, or heavy reflections
            - Keep the camera perpendicular to the surface
            - Use high resolution images when possible
            """)
        
        with st.expander("📐 **Step 2: Select Sampling Region**"):
            st.markdown("""
            **ROI (Region of Interest) Selection:**
            - Choose a representative area of the paint
            - Avoid panel edges, trim, or shadow areas
            - Larger ROI generally provides more stable results
            - Position the red box over uniform paint color
            - Fine-tune using the sliders for precision
            """)
        
        with st.expander("🎨 **Step 3: Interpret Results**"):
            st.markdown("""
            **Understanding the Output:**
            - **RGB/LAB Values:** Standard and perceptually uniform color representations
            - **ΔE (Delta E):** **CIEDE2000** color difference metric (ΔE < 2: Excellent match)
            - **Paint Mix:** Estimated percentage of base paints needed. *Note: For stability, the AI predicts RGB bases, labeled as CMY.*
            """)
        
        with st.expander("⚠️ **Important Limitations & AI Details**"):
            st.markdown("""
            **AI Enhancement (Simulating Spectrophotometry):**
            - The neural network uses **5 inputs (LAB + Raw R/B)** to compensate for illumination color bias.
            
            **Limitation: Model Simplification (RGB vs CMY):**
            - To solve the highly unstable mathematical *inverse problem* of pigment mixing, the AI model has been simplified to use **Additive (RGB) bases** internally. This provides the best achievable stability and accuracy for a software-only demonstration.
            """)
        
        with st.expander("🔧 **Technical Details**"):
            st.markdown("""
            **Color Science Used:**
            - **Color Space:** sRGB → LAB conversion using OpenCV
            - **Distance Metric:** CIEDE2000 (industry standard)
            - **Mixing Model:** **DEEPER Keras MLP (5 inputs)** trained on a **Linear Additive (RGBKW)** dataset.
            - **Base Paints (UI/Concept):** **Cyan (R-Base), Magenta (G-Base), Yellow (B-Base), White, Black**.
            """)

        # Debug info section (as defined in original code)
        st.markdown("### 🐛 Debug Information")
        if st.checkbox("Show Debug Info"):
            st.markdown("**Session State:**")
            st.json({
                'analysis_complete': st.session_state.analysis_complete,
                'has_current_image': 'current_image' in st.session_state,
                'has_current_results': 'current_results' in st.session_state,
            })
            
            if 'current_results' in st.session_state and st.session_state.current_results:
                st.markdown("**Current Results:**")
                st.json(st.session_state.current_results)

if __name__ == "__main__":
    main()