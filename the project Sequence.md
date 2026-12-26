How the system will work
Imagine a student entering school:
1. The USB webcam captures the student's face.
2. The face detection model identifies the face.
3. The liveness model checks whether the person is physically present rather than a photo displayed on a phone.
4. The recognition model extracts a 512-dimensional face embedding.
5. The matching engine compares the embedding against registered students.
6. If the match is sufficiently reliable, the Tkinter GUI displays:
the Splits (one for the videocapture and one for Diaplaying the name of the student)
7. The Raspberry Pi sends an attendance request to the backend.
8. The backend checks whether this student already has an attendance record for the relevant school day/session.
9. If no record exists, it creates one.
10. The parents' and school's dashboards can display the attendance.

the project requirnments :
1) Face regconition model with high accuracy at least 90 and liveness model that doesn't detect the photos on the phone screen , just the actual faces