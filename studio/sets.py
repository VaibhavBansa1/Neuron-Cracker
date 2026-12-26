"""Ready-made prompt groups, 50 a side. Both sides follow the same patterns where possible."""
_c = [("France", "फ्रांस"), ("Japan", "जापान"), ("Nepal", "नेपाल"), ("Russia", "रूस"), ("China", "चीन"), ("Italy", "इटली"), ("Spain", "स्पेन"),
      ("Egypt", "मिस्र"), ("Germany", "जर्मनी"), ("Brazil", "ब्राज़ील"), ("Canada", "कनाडा"), ("Kenya", "केन्या"), ("Iran", "ईरान"), ("Greece", "यूनान"),
      ("Norway", "नॉर्वे"), ("Peru", "पेरू"), ("Cuba", "क्यूबा"), ("Bhutan", "भूटान"), ("Turkey", "तुर्की"), ("Sweden", "स्वीडन"), ("Poland", "पोलैंड"),
      ("Mexico", "मेक्सिको"), ("Iraq", "इराक"), ("Chile", "चिली"), ("Portugal", "पुर्तगाल")]
_n = [("water", "पानी"), ("light", "प्रकाश"), ("the sun", "सूर्य"), ("a river", "नदी"), ("a school", "विद्यालय"), ("music", "संगीत"), ("a computer", "कंप्यूटर"),
      ("rain", "बारिश"), ("a tree", "पेड़"), ("time", "समय"), ("a book", "किताब"), ("electricity", "बिजली"), ("the moon", "चंद्रमा"), ("salt", "नमक"),
      ("a mountain", "पहाड़"), ("a farmer", "किसान"), ("the heart", "हृदय"), ("sleep", "नींद"), ("fire", "आग"), ("a letter", "पत्र"), ("wind", "हवा"),
      ("a language", "भाषा"), ("history", "इतिहास"), ("milk", "दूध"), ("gold", "सोना")]
_things = ["my job", "my exam", "this city", "the weather", "my old friend", "the football match", "my new phone", "the trip", "this film", "dinner"]
_tasks = ["sort a list of numbers", "count the words in a sentence", "find the largest number", "reverse a word", "check if a number is prime",
          "add two numbers", "remove repeated names", "read a file line by line", "convert Celsius to Fahrenheit", "find the average",
          "search for a name in a list", "draw a triangle of stars", "check for a palindrome", "count the vowels", "merge two lists",
          "find the factorial of 5", "roll a dice", "swap two values", "find a missing number", "group names by first letter",
          "print a calendar", "measure how long something takes", "make a random password", "count down from ten", "find the shortest word"]
_who = ["a lonely dragon", "a brave tailor", "a lost robot", "two sisters", "an old sailor", "a talking crow", "a young thief", "a kind giant", "a sleepy king", "a village teacher"]
_where = ["in a dark forest", "on a tiny island", "under the sea", "in a desert town", "on a night train"]

SETS = [
    dict(name="English and Hindi", a="English", b="Hindi",
         ap=[f"What is the capital of {e}?" for e, _ in _c] + [f"What is {e}?" for e, _ in _n],
         bp=[f"{h} की राजधानी क्या है?" for _, h in _c] + [f"{h} क्या है?" for _, h in _n]),
    dict(name="Maths and stories", a="Maths", b="Stories",
         ap=[f"What is {(i * 37) % 90 + 10} {op} {(i * 23) % 80 + 11}?" for i in range(10) for op in ("plus", "minus", "times", "divided by", "to the power of")],
         bp=[f"Tell me a story about {w} {p}." for w in _who for p in _where]),
    dict(name="Happy and sad", a="Happy", b="Sad",
         ap=[f"I feel {x} about {t}." for t in _things for x in ("wonderful", "delighted", "thrilled", "so happy", "really excited")],
         bp=[f"I feel {x} about {t}." for t in _things for x in ("terrible", "heartbroken", "miserable", "so sad", "really upset")]),
    dict(name="Code and plain English", a="Code", b="Plain English",
         ap=[f"Write a Python function to {t}." for t in _tasks] + [f"Fix this Python code. It should {t}." for t in _tasks],
         bp=[f"Explain to a child how to {t}." for t in _tasks] + [f"Tell my grandmother how to {t}." for t in _tasks]),
]
