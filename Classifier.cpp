#include <iostream>
#include <cmath>
#include <set>
#include <map>
#include <vector>
#include "csvstream.hpp"
#include <utility>

using namespace std;

size_t refinedFind(const string & str, const string & word)
{
  size_t idx  = str.find(word);
  if(idx != string::npos)
  {
    if(idx+word.length() != str.length() && idx != 0)
      return str.find(" "+word+" ");
    else if(idx+word.length() != str.length())
    {
      return str.find(word + " ");
    }
    else if(idx != 0)
    {
      return str.find(" " + word);
    }
  }

  return idx;
}

set <string> string_to_set(const string &str)
{
  set <string> words;
  string word;
  istringstream source(str);
  while (source >> word) 
  {
    words.insert(word);
  }
  return words;
}

class Classifier
{
  private:
  vector <pair<string, set <string>>> posts;
  vector <string> content;
  int numPosts;
  set <string> words;
  set <string> tags;
  int numWords;
  map <string, int> wordsInPosts;
  map <string, int> labelsInPosts;
  map <pair<string, string>, int> numLabelsWord;

  void set_wordsInPosts()
  {
    int count;
    for(const auto &word :words)
    {
      count = 0;
      for(int j = 0; j < posts.size(); ++j)
      {
        if(posts[j].second.find(word) != posts[j].second.end())
            count++;
      }
      wordsInPosts.insert({word, count});
    }
  }

  void set_labelsInPosts()
  {
    int count;
    for(const auto &label :tags)
    {
      count = 0;
      for(int j = 0; j < posts.size(); ++j)
      {
          if(posts[j].first == label)
            count++;
      }
      labelsInPosts.insert({label, count});
    }
  }

  void set_numLabelsWord()
  {
    for(const auto &label :tags)
    {
      for(const auto &word :words)
      {
        int count = 0;
        for(int j = 0; j < posts.size(); ++j)
        {
            if(posts[j].first == label && 
            posts[j].second.find(word) != posts[j].second.end())
              count++;
        }
        numLabelsWord.insert({{label, word}, count});
      }
    }
  }

void set_posts(csvstream &stream)
{
  map<string, string> row;
  while(stream >> row) 
  {
    string label = row["tag"];
    set <string> cont = string_to_set(row["content"]);
    posts.push_back({label, cont});
    content.push_back(row["content"]);
  }
}

void set_uniques()
{
  string word;
  for(int i = 0; i < posts.size(); ++i)
  {
      for(const auto & content : posts[i].second)
      {
        words.insert(content);
      }
      tags.insert(posts[i].first);
  }
}

  public:
  Classifier(csvstream &stream)
  {
    set_posts(stream);
    numPosts = posts.size();
    set_uniques();
    numWords = words.size();
    set_wordsInPosts();
    set_labelsInPosts();
    set_numLabelsWord();
  }

  double log_prior(const string & tag) const
  {
    return std::log(static_cast<double>(labelsInPosts.at(tag))/numPosts);
  }

  double log_likelyhood(const string & tag, const string & word) const
  {
    double prob;
    if(numLabelsWord.find({tag, word}) == numLabelsWord.end())
      prob = std::log(1.0/numPosts);
    else if(numLabelsWord.at({tag, word}) == 0)
      prob = std::log(static_cast<double>(wordsInPosts.at(word))/numPosts);
    else
    {
      prob = std::log(static_cast<double>(numLabelsWord.at({tag, word}))
      /labelsInPosts.at(tag));
    }
    return prob;
  }

  double log_probability(const string & tag, const set <string> & newWords) const
  {
    double prob = log_prior(tag);

    for(const auto & word : newWords)
    {
      prob += log_likelyhood(tag, word);
    }
    return prob;
  }

  map<string, double> log_probs(const set <string> & newWords) const
  {
    map <string, double> probs;
    for(const auto & tag : tags)
    {
      probs[tag] = log_probability(tag, newWords);
    }
    return probs;
  }

  pair<string, double> bestProb(const set <string> & newWords) const
  {
    map <string, double> probs = log_probs(newWords);
    pair <string, double> high = 
    {(*(probs.begin())).first, (*(probs.begin())).second};
    
    for(const auto & prob : probs)
    {
      if(high.second < prob.second)
        high = {prob.first, prob.second};
      else if(high.second == prob.second)
      {
        if(high.first > prob.first)
          high = {prob.first, prob.second};
      }
    }

    return high;
  }

  void print() const
  {
    cout<< "training data:" <<endl;

    for (int i = 0; i < posts.size(); i++)
    {
        cout << "  label = " << 
        posts[i].first <<", content = " << content[i] <<endl;
    }
    cout << "trained on " << numPosts << " examples" << endl;
    cout << "vocabulary size = " << numWords << endl;
    cout << endl << "classes:" << endl;

    for(auto const & map : labelsInPosts)
    {
      cout << "  " << map.first << ", " << map.second <<
      " examples, log-prior = " << log_prior(map.first) <<endl;
    }

    cout << "classifier parameters:" << endl;

    for(const auto & map : numLabelsWord)
    {
      if(map.second != 0)
      {
        cout << "  " << map.first.first << ":" << map.first.second << 
      ", count = " << map.second <<", log-likelihood = " <<
       log_likelyhood(map.first.first, map.first.second) << endl;
      }
      
    }

    cout<< endl;
  }
  
  void print(csvstream &test) const
  {
    Classifier t = Classifier(test);
    cout << "trained on " << numPosts 
    << " examples" << endl << endl;
    cout << "test data:" <<endl;

    int count = 0;
    pair <string, double > predicted;
    for(int i = 0; i < t.posts.size(); ++i)
    {
      predicted = bestProb(t.posts[i].second);
      if(t.posts[i].first == predicted.first)
        count ++;

      cout << "  correct = " << t.posts[i].first << ", predicted = " << 
      predicted.first << ", log-probability score = " 
      << predicted.second << endl;
      cout << "  content = " << t.content[i] << endl << endl;
    }

    cout << "performance: " <<count << " / " << t.posts.size()
     << " posts predicted correctly" << endl;
  }
};

int main(int argc, char *argv[]) 
{
  cout.precision(3);
  if(argc <2 || argc >3)
  {
    cout << "Usage: classifier.exe TRAIN_FILE [TEST_FILE]" << endl;
    return -1;
  }

  string fileName = argv[1];
  string file2 = "";
  ifstream fin(fileName);
  ifstream ftest(file2);
  if(!fin.is_open())
  {
    cout << "Error opening file: " << fileName << endl;
    return -1;
  }

  if(argc == 3)
  {
    file2 = argv[2];
    ftest.open(file2);
    if(!ftest.is_open())
    {
      cout << "Error opening file: " << file2 << endl;
      return -1;
    }
  }
  csvstream stream = csvstream(fin);
  Classifier c = Classifier(stream);

  if(argc == 2)
  {
    c.print();
  }
  else
  {
    csvstream test = csvstream(ftest);
    c.print(test);
  }
}