import serial
import time

ARDUINO_PORT = "COM5"  # Change this to your actual Arduino port
BAUD_RATE = 9600

def main():
    try:
        arduino = serial.Serial(ARDUINO_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        print("Connected to Arduino.")
    except Exception as e:
        print(f"Could not connect to Arduino: {e}")
        return

    try:
        while True:
            user_input = input("Enter score 0-100, b for beep, or q to quit: ")

            if user_input.lower() == "q":
                break

            if user_input.lower() == "b":
                arduino.write(b"BEEP\n")
                print("Sent: BEEP")
                continue

            try:
                score = int(user_input)
            except ValueError:
                print("Please enter a number, b, or q.")
                continue

            arduino.write(f"SCORE:{score}\n".encode())
            print(f"Sent: SCORE:{score}")

    finally:
        arduino.close()
        print("Arduino connection closed.")

if __name__ == "__main__":
    main()