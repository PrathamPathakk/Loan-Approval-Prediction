# base image
FROM python:3.9
# working dir
WORKDIR /app
# copy command
COPY . /app
# run command
RUN pip install -r requirements.txt
# ports
EXPOSE 5000
# command
CMD ["python", "app.py"]
