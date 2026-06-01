const int GREEN_LED = 8;
const int RED_LED = 10;
const int SPEAKER = 6;
const int BUTTON_PIN = 2;

bool lastButtonReading = HIGH;
bool stableButtonState = HIGH;
unsigned long lastDebounceTime = 0;
const unsigned long DEBOUNCE_DELAY = 50;

void setup() {
  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(SPEAKER, OUTPUT);

  // Internal pull-up means:
  // not pressed = HIGH
  // pressed = LOW
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, LOW);

  Serial.begin(9600);
}

void loop() {
  checkButton();
  readSerialCommands();
}

void readSerialCommands() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "BEEP") {
      playRepBeep();
    }
    else if (command.startsWith("SCORE:")) {
      int score = command.substring(6).toInt();
      showScore(score);
    }
  }
}

void checkButton() {
  bool currentReading = digitalRead(BUTTON_PIN);

  if (currentReading != lastButtonReading) {
    lastDebounceTime = millis();
  }

  if ((millis() - lastDebounceTime) > DEBOUNCE_DELAY) {
    if (currentReading != stableButtonState) {
      stableButtonState = currentReading;

      // Button press happens when state becomes LOW
      if (stableButtonState == LOW) {
        Serial.println("BTN:NEXT");
      }
    }
  }

  lastButtonReading = currentReading;
}

void showScore(int score) {
  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, LOW);

  if (score >= 90) {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, LOW);
  } 
  else if (score >= 70) {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, HIGH);
  } 
  else {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, HIGH);
  }
}

void playRepBeep() {
  tone(SPEAKER, 2048, 300);
}