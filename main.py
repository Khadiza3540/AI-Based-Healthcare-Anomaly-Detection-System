import sys
import pandas as pd
import joblib

from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QFormLayout,
    QMessageBox
)

# =========================================
# Load Saved Model and Scaler
# =========================================

model = joblib.load("notebooks/healthcare_anomaly_model.pkl")
scaler = joblib.load("notebooks/healthcare_scaler.pkl")
# =========================================
# PySide6 UI Application
# =========================================

class HealthcareAnomalyApp(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Healthcare Anomaly Detection System")
        self.setGeometry(300, 200, 500, 400)

        # Main Layout
        layout = QVBoxLayout()

        # Form Layout
        form_layout = QFormLayout()

        # Store input fields
        self.inputs = {}

        # Input Fields
        fields = {
            "Number of Services": "Number of Services",
            "Number of Medicare Beneficiaries": "Medicare Beneficiaries",
            "Number of Distinct Medicare Beneficiary/Per Day Services": "Distinct Services",
            "Average Medicare Allowed Amount": "Allowed Amount",
            "Average Submitted Charge Amount": "Submitted Charge",
            "Average Medicare Payment Amount": "Payment Amount",
            "Average Medicare Standardized Amount": "Standardized Amount"
        }

        # Create Inputs
        for feature, label_text in fields.items():

            input_box = QLineEdit()
            input_box.setPlaceholderText("Enter numeric value")

            self.inputs[feature] = input_box

            form_layout.addRow(QLabel(label_text), input_box)

        # Prediction Button
        self.button = QPushButton("Check Anomaly")
        self.button.clicked.connect(self.check_anomaly)

        # Add widgets
        layout.addLayout(form_layout)
        layout.addWidget(self.button)

        self.setLayout(layout)

    # =========================================
    # Prediction Function
    # =========================================

    def check_anomaly(self):
        try:
            user_data = {}

            for feature, input_box in self.inputs.items():
                value = input_box.text().strip()

                if value == "":
                    QMessageBox.critical(
                        self,
                        "Input Error",
                        f"Please enter value for: {feature}"
                    )
                    return

                user_data[feature] = float(value)

            input_df = pd.DataFrame([user_data])
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)

            if prediction[0] == -1:
                QMessageBox.warning(
                    self,
                    "Prediction Result",
                    "Anomaly Detected!\n\nThis healthcare record appears suspicious or unusual."
                )
            else:
                QMessageBox.information(
                    self,
                    "Prediction Result",
                    "Normal Record\n\nThis healthcare record appears normal."
                )

        except Exception as e:
            QMessageBox.critical(
                self,
                "Actual Error",
                str(e)
            )

# =========================================
# Run Application
# =========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = HealthcareAnomalyApp()
    window.show()

    sys.exit(app.exec())