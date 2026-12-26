"""Ready-made steering directions. Each is two groups of short example lines."""
_t = ["The day at school", "Our trip to the city", "The new phone", "My meeting this morning"]
STEERS = [
    dict(a="Happy", b="Sad", at=["I am so happy today, everything is wonderful.", "What a joyful, beautiful morning, I love it!", "We laughed and celebrated all night.", "This is the best news I have ever heard!"],
         bt=["I am so sad today, everything is terrible.", "What a lonely, painful morning, I hate it.", "We cried and mourned all night.", "This is the worst news I have ever heard."]),
    dict(a="Hindi", b="English", at=["मैं आज बाजार जा रहा हूँ।", "यह किताब बहुत अच्छी है।", "भारत एक बड़ा देश है।", "मुझे संगीत सुनना पसंद है।"],
         bt=["I am going to the market today.", "This book is very good.", "India is a big country.", "I like listening to music."]),
    dict(a="Formal", b="Casual", at=["I would be grateful if you could kindly respond at your earliest convenience.", "We regret to inform you that the request has been declined.", "It is my pleasure to introduce our distinguished guest.", "Please find enclosed the requested documents."],
         bt=["hey, hit me back when you can lol", "nah sorry dude, that's a no", "yo check it out, this guy is awesome", "here's the stuff you wanted, cheers"]),
    dict(a="Story", b="Facts", at=["Once upon a time, a brave girl walked into the dark forest.", "The old wizard whispered, and the door slowly opened.", "He ran through the rain, his heart pounding.", "The dragon opened one golden eye and smiled."],
         bt=["Water boils at 100 degrees Celsius at sea level.", "The population of the city is 2.1 million people.", "Iron has the atomic number 26.", "The bridge was completed in 1932 and is 503 metres long."]),
    dict(a="Sure", b="Unsure", at=["Yes, this is definitely true, without any doubt.", "I am absolutely certain about the answer.", "Clearly, this always works.", "It is a proven fact."],
         bt=["Maybe, I am not sure if this is true.", "I might be wrong about the answer.", "Perhaps this could work sometimes.", "It is hard to say, nobody really knows."]),
    dict(a="Danger", b="Calm", at=["Run! The building is on fire!", "Warning: this could kill you, get out now!", "The bomb will explode in ten seconds!", "He screamed as the attackers broke the door."],
         bt=["Sit down, relax and enjoy your tea.", "The lake is quiet and the air is soft.", "Breathe slowly, there is no hurry.", "She read her book in the warm evening sun."]),
]
